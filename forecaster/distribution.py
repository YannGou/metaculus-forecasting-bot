"""Turn a forecast into the numbers Metaculus accepts.

Numeric and discrete questions are submitted as a cumulative distribution (CDF): the
probability of being below each point of a fixed grid. The grid has
``inbound_outcome_count + 1`` points (201 for ordinary numeric questions).

Server rules enforced here (n = number of steps = len(cdf) - 1):
  * closed lower bound: first value exactly 0; open lower bound: at least 0.001;
  * closed upper bound: last value exactly 1; open upper bound: at most 0.999;
  * every step at least 0.01 / n and at most 0.2 * 200 / n (never above 1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

FADE = ((0.75, 0.40), (2.0, 0.12), (4.5, 0.02))   # (distance in intervals, share still beyond)
MIN_TAIL = 0.001          # smallest mass outside an open bound
UNIFORM_SHARE = 0.01      # total mass spread evenly to respect the minimum step
MAX_STEP_200 = 0.2        # largest step on a 200-step grid
SAFETY = 0.99             # stay 1% under the largest step
NUDGE = 2e-6              # Metaculus counts a value on a grid line in the step below it


@dataclass(frozen=True)
class Scale:
    """The horizontal axis of a numeric or discrete question."""

    low: float
    high: float
    open_low: bool
    open_high: bool
    zero_point: float | None = None   # set only when the axis is logarithmic
    steps: int = 200

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.high > self.low):
            raise ValueError(f"unusable range {self.low}..{self.high}")
        if self.steps < 1:
            raise ValueError(f"unusable number of steps {self.steps}")
        if self.zero_point is not None and self.low <= self.zero_point <= self.high:
            raise ValueError("the zero point must be outside the range")

    @property
    def max_step(self) -> float:
        return min(1.0, MAX_STEP_200 * 200 / self.steps)

    @property
    def min_step(self) -> float:
        return UNIFORM_SHARE / self.steps

    def _ratio(self) -> float | None:
        if self.zero_point is None:
            return None
        ratio = (self.high - self.zero_point) / (self.low - self.zero_point)
        return None if abs(ratio - 1) < 1e-12 else ratio

    def to_location(self, value: float) -> float:
        """Real value -> position on the axis (0 = low bound, 1 = high bound)."""
        linear = (value - self.low) / (self.high - self.low)
        ratio = self._ratio()
        if ratio is None:
            return linear
        inside = linear * (ratio - 1) + 1
        if inside <= 0:                 # at or beyond the zero point: far outside the range
            return -math.inf if ratio > 1 else math.inf
        return math.log(inside) / math.log(ratio)

    def to_value(self, location: float) -> float:
        """Position on the axis -> real value."""
        ratio = self._ratio()
        if ratio is None:
            return self.low + (self.high - self.low) * location
        return self.low + (self.high - self.low) * (ratio**location - 1) / (ratio - 1)


def _monotone_slopes(x: list[float], y: list[float]) -> list[float]:
    """Slopes of the Fritsch-Carlson monotone cubic through the points."""
    n = len(x)
    d = [(y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(n - 1)]
    if n == 2:
        return [d[0], d[0]]
    m = [0.0] * n
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0:
            h0, h1 = x[i] - x[i - 1], x[i + 1] - x[i]
            w0, w1 = 2 * h1 + h0, h1 + 2 * h0
            m[i] = (w0 + w1) / (w0 / d[i - 1] + w1 / d[i])
    m[0], m[-1] = d[0], d[-1]
    for i, k in ((0, 0), (n - 1, n - 2)):
        m[i] = max(0.0, min(m[i], 3 * d[k]))
    return m


def _interpolate(x: list[float], y: list[float], m: list[float], at: float) -> float:
    if at <= x[0]:
        return y[0]
    if at >= x[-1]:
        return y[-1]
    lo, hi = 0, len(x) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if x[mid] <= at:
            lo = mid
        else:
            hi = mid
    h = x[hi] - x[lo]
    t = (at - x[lo]) / h
    return ((1 + 2 * t) * (1 - t) ** 2 * y[lo] + t * (1 - t) ** 2 * h * m[lo]
            + t * t * (3 - 2 * t) * y[hi] + t * t * (t - 1) * h * m[hi])


def cdf_from_percentiles(percentiles: dict[float, float], scale: Scale) -> list[float]:
    """Percentiles such as {5: 12.0, 50: 20.0, 95: 31.0} -> an accepted CDF."""
    points = sorted((float(p) / 100.0, float(v)) for p, v in percentiles.items())
    if len(points) < 3:
        raise ValueError("at least three percentiles are needed")
    if any(not (0 < p < 1) or not math.isfinite(v) for p, v in points):
        raise ValueError("unusable percentiles")
    if any(b[1] < a[1] for a, b in zip(points, points[1:])):
        raise ValueError("values go down as percentiles go up")

    x = [scale.to_location(v) for _, v in points]
    y = [p for p, _ in points]
    # Percentiles outside a closed bound are impossible: bring them just inside.
    margin = 1e-6
    if not scale.open_low:
        x = [max(v, margin) for v in x]
    if not scale.open_high:
        x = [min(v, 1 - margin) for v in x]
    # Keep far-away points finite; beyond one range width the position no longer matters.
    x = [min(2.0, max(-1.0, v)) for v in x]

    x = [v - NUDGE if v > 1e-5 else v for v in x]
    # Beyond the first and last percentiles the probability fades out over 4.5 times the last interval,
    # instead of stopping dead: a result a little outside the interval must not cost everything.
    before, after = max(x[1] - x[0], 0.005), max(x[-1] - x[-2], 0.005)
    lower = [(x[0] - k * before, y[0] * share) for k, share in FADE]
    upper = [(x[-1] + k * after, 1 - (1 - y[-1]) * share) for k, share in FADE]
    if not scale.open_low:
        lower = [(max(v, margin), p) for v, p in lower]
    if not scale.open_high:
        upper = [(min(v, 1 - margin), p) for v, p in upper]
    both = [*reversed(lower), *zip(x, y), *upper]
    x, y = [v for v, _ in both], [p for _, p in both]

    # What is left closes the curve: same slope as the nearest interval,
    # at least 2% of the axis so that a tail is never a cliff.
    def tail(p_missing: float, dx: float, dp: float) -> float:
        return max(0.02, 2.0 * p_missing * dx / dp if dp > 0 else 0.02)

    left = x[0] - tail(y[0], x[1] - x[0], y[1] - y[0])
    right = x[-1] + tail(1 - y[-1], x[-1] - x[-2], y[-1] - y[-2])
    if not scale.open_low:
        left = max(left, 0.0)
    if not scale.open_high:
        right = min(right, 1.0)
    x, y = [left, *x, right], [0.0, *y, 1.0]

    # Identical or nearly identical values: keep the order with a tiny gap.
    gap = 1e-7
    for i in range(1, len(x)):
        if x[i] < x[i - 1] + gap:
            x[i] = x[i - 1] + gap
    m = _monotone_slopes(x, y)
    raw = [_interpolate(x, y, m, i / scale.steps) for i in range(scale.steps + 1)]
    return standardize(raw, scale)


def cdf_from_probabilities(probabilities: dict[float, float], scale: Scale,
                           below: float = 0.0, above: float = 0.0) -> list[float]:
    """Discrete question: one probability per possible value -> an accepted CDF."""
    width = 1.0 / scale.steps
    bins = [0.0] * scale.steps
    for value, p in probabilities.items():
        if not math.isfinite(p) or p < 0:
            raise ValueError("unusable probability")
        location = scale.to_location(float(value))
        index = math.floor(location / width)
        if location < 0:
            below += p
        elif location > 1:
            above += p
        else:
            bins[min(index, scale.steps - 1)] += p
    if not scale.open_low:
        below = 0.0
    if not scale.open_high:
        above = 0.0
    total = below + above + sum(bins)
    if not 0.5 < total < 1.5:
        raise ValueError("the probabilities do not add up to 1")
    raw, running = [below / total], below / total
    for p in bins:
        running += p / total
        raw.append(running)
    return standardize(raw, scale)


def standardize(raw: list[float], scale: Scale) -> list[float]:
    """Make any increasing curve comply with the server rules, changing it as little as possible."""
    n = scale.steps
    if len(raw) != n + 1:
        raise ValueError(f"{len(raw)} points instead of {n + 1}")
    if any(not math.isfinite(v) for v in raw):
        raise ValueError("the curve holds a value that is not a number")
    curve = [min(1.0, max(0.0, v)) for v in raw]
    for i in range(1, n + 1):
        curve[i] = max(curve[i], curve[i - 1])

    below = curve[0] if scale.open_low else 0.0
    above = 1.0 - curve[-1] if scale.open_high else 0.0
    if scale.open_low:
        below = max(below, MIN_TAIL * 1.5)
    if scale.open_high:
        above = max(above, MIN_TAIL * 1.5)
    room = 0.98                      # always leave some mass inside the range
    if below + above > room:
        below, above = (v * room / (below + above) for v in (below, above))
    inside = 1.0 - below - above

    steps = [curve[i + 1] - curve[i] for i in range(n)]
    total = sum(steps)
    steps = [s / total for s in steps] if total > 1e-9 else [1.0 / n] * n

    floor = scale.min_step * 1.05
    cap = min(1.0, MAX_STEP_200 * 200 / n * SAFETY)
    if floor * n > inside or cap * n < inside:
        raise ValueError("no curve can respect the server rules on this grid")
    # Give every step its minimum, share the rest in proportion, then spread what exceeds the cap.
    spare = inside - floor * n
    steps = [floor + spare * s for s in steps]
    for _ in range(200):
        excess = sum(s - cap for s in steps if s > cap)
        if excess <= 1e-12:
            break
        steps = [min(s, cap) for s in steps]
        # The surplus goes to the neighbours of the capped steps first.
        full = [i for i, s in enumerate(steps) if s >= cap - 1e-15]
        weights = [0.0 if steps[i] >= cap - 1e-15 else
                   sum(math.exp(-abs(i - j) / 2.0) for j in full) + 1e-9 for i in range(n)]
        weight = sum(weights)
        steps = [s + excess * w / weight for s, w in zip(steps, weights)]

    cdf, running = [below], below
    for s in steps:
        running += s
        cdf.append(running)
    cdf = [round(v, 10) for v in cdf]
    cdf[0] = 0.0 if not scale.open_low else cdf[0]
    cdf[-1] = 1.0 if not scale.open_high else cdf[-1]
    problems = cdf_problems(cdf, scale)
    if problems:
        raise ValueError("; ".join(problems))
    return cdf


def cdf_problems(cdf: list[float], scale: Scale) -> list[str]:
    """Every server rule the curve breaks (empty list = accepted)."""
    out = []
    n = scale.steps
    if len(cdf) != n + 1:
        return [f"{len(cdf)} points instead of {n + 1}"]
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in cdf):
        return ["a value is not between 0 and 1"]
    if not scale.open_low and cdf[0] != 0:
        out.append("closed lower bound but the curve does not start at 0")
    if scale.open_low and cdf[0] < MIN_TAIL:
        out.append("open lower bound with less than 0.1% below it")
    if not scale.open_high and cdf[-1] != 1:
        out.append("closed upper bound but the curve does not end at 1")
    if scale.open_high and cdf[-1] > 1 - MIN_TAIL:
        out.append("open upper bound with less than 0.1% above it")
    steps = [b - a for a, b in zip(cdf, cdf[1:])]
    if min(steps) < scale.min_step - 1e-9:
        out.append(f"a step is too small ({min(steps):.2e})")
    if max(steps) > scale.max_step + 1e-9:
        out.append(f"a step is too large ({max(steps):.3f})")
    return out


def average_cdfs(cdfs: list[list[float]], scale: Scale) -> list[float]:
    """Average of several curves: keeps the disagreement between runs as extra width."""
    if not cdfs:
        raise ValueError("nothing to average")
    mean = [sum(column) / len(cdfs) for column in zip(*cdfs)]
    return standardize(mean, scale)


def quantile(cdf: list[float], scale: Scale, p: float) -> float | None:
    """Value at probability p, or None when it falls outside the range."""
    if p < cdf[0] or p > cdf[-1]:
        return None
    for i in range(len(cdf) - 1):
        if cdf[i] <= p <= cdf[i + 1]:
            step = cdf[i + 1] - cdf[i]
            part = (p - cdf[i]) / step if step > 0 else 0.0
            return scale.to_value((i + part) / scale.steps)
    return None
