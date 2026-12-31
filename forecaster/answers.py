"""Read the models' answers, check them, combine them and prepare what is sent to Metaculus."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass

from . import config, prompts
from .distribution import (Scale, average_cdfs, cdf_from_percentiles, cdf_from_probabilities,
                           quantile)
from .metaculus import Question


class BadAnswer(Exception):
    """The text holds no usable forecast. The message goes to the public log: no figure in it."""


def last_json(text: str, key: str) -> dict:
    """The last JSON object holding this key, inside or outside a code block."""
    decoder = json.JSONDecoder()
    end = None
    for start in (m.start() for m in re.finditer(r"\{", text)):
        if end is not None and start < end[1]:
            continue                        # inside the object already read
        try:
            value, length = decoder.raw_decode(text[start:])
        except ValueError:
            continue
        if isinstance(value, dict) and key in value:
            end = (value, start + length)
    if end is None:
        raise BadAnswer("no JSON block")
    if re.search(key + r"\W{0,3}:", text[end[1]:]):
        raise BadAnswer("the final JSON block is damaged")    # do not fall back on an earlier draft
    return end[0]


def to_number(value) -> float:
    if isinstance(value, bool):
        raise BadAnswer("not a number")
    if isinstance(value, str):
        value = value.replace("\u2212", "-").replace("%", "").replace(" ", "")
        if re.fullmatch(r"-?[1-9]\d{0,2}(,\d{3})+(\.\d+)?", value):
            value = value.replace(",", "")  # thousands only: "3,5" or "0,420" is a decimal
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise BadAnswer("not a number") from None
    if not math.isfinite(result):
        raise BadAnswer("not a number")
    return result


def _same(text: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", " ", plain, flags=re.UNICODE).strip().casefold()


def read(q: Question, text: str, strict: bool = True):
    """float (binary), dict (multiple choice) or CDF (numeric, discrete).

    Strict: also refuse figures that are possible but look like a wrong unit. When a second reading
    confirms them, they are believed.
    """
    if q.kind == "binary":
        percent = to_number(last_json(text, "probability_percent")["probability_percent"])
        if not 0 <= percent <= 100:
            raise BadAnswer("probability outside 0-100%")
        if 0 < percent < 1:                 # 0.62 may mean 62%: ask rather than guess
            raise BadAnswer("probability written as a fraction")
        return percent / 100
    if q.kind == "multiple_choice":
        return _options(q, last_json(text, "probabilities_percent")["probabilities_percent"])
    if prompts.asks_each_value(q):
        return _values(q, last_json(text, "values_percent"))
    return _percentiles(q, last_json(text, "percentiles")["percentiles"], strict)


def _options(q: Question, given) -> dict[str, float]:
    if not isinstance(given, dict):
        raise BadAnswer("no probabilities")
    exact = {str(k): to_number(v) for k, v in given.items()}
    loose = {_same(k): v for k, v in exact.items()}
    if len({_same(o) for o in q.options}) != len(q.options):
        loose = {}                          # two options look alike: exact names only
    out = {}
    for option in q.options:
        value = exact.get(option, loose.get(_same(option)))
        if value is None:
            raise BadAnswer(f"option missing: {option}")
        if value < 0:
            raise BadAnswer("negative probability")
        out[option] = value
    if len(exact) != len(q.options):
        raise BadAnswer("unknown option")
    total = sum(out.values())
    if not 70 <= total <= 140:
        raise BadAnswer("the options do not add up to 100%")
    return {k: v / total for k, v in out.items()}


def _values(q: Question, data: dict) -> list[float]:
    given = data.get("values_percent")
    if not isinstance(given, dict) or not given:
        raise BadAnswer("no values")
    allowed = q.values()
    half = (q.scale.high - q.scale.low) / q.scale.steps / 2
    chances: dict[float, float] = {}
    below = to_number(data.get("below_percent") or 0)
    above = to_number(data.get("above_percent") or 0)
    for key, percent in given.items():
        value, percent = to_number(key), to_number(percent)
        nearest = min(allowed, key=lambda v: abs(v - value))
        if abs(nearest - value) <= half * 0.5:
            chances[nearest] = chances.get(nearest, 0.0) + percent
        elif value < allowed[0] and q.scale.open_low:
            below += percent
        elif value > allowed[-1] and q.scale.open_high:
            above += percent
        elif percent > 0:
            raise BadAnswer("impossible value")
    if min([below, above, *chances.values()]) < 0:
        raise BadAnswer("negative probability")
    total = below + above + sum(chances.values())
    if not 70 <= total <= 140:
        raise BadAnswer("the values do not add up to 100%")
    try:
        return cdf_from_probabilities({v: p / total for v, p in chances.items()}, q.scale,
                                      below / total, above / total)
    except ValueError as error:
        raise BadAnswer(str(error)) from None


def _percentiles(q: Question, given, strict: bool) -> list[float]:
    if not isinstance(given, dict):
        raise BadAnswer("no percentiles")
    points = {to_number(k): to_number(v) for k, v in given.items()}
    scale: Scale = q.scale
    if 50 not in points or len(points) < 5:
        raise BadAnswer("percentiles missing")
    width = scale.high - scale.low
    middle = points[50]
    # A median far outside the range nearly always means a wrong unit.
    low = scale.low - (5 * width if scale.open_low else 0.02 * width)
    high = scale.high + (5 * width if scale.open_high else 0.02 * width)
    if not low <= middle <= high or (scale.low > 0 and middle < scale.low / 50):
        raise BadAnswer("median far outside the range, probably a wrong unit")
    if strict and scale.zero_point is None and scale.low >= 0 and 0 < middle < scale.high / 1000:
        raise BadAnswer("median tiny for this range, probably a wrong unit")
    try:
        return cdf_from_percentiles(points, scale)
    except ValueError as error:
        raise BadAnswer(str(error)) from None


# ---------------------------------------------------------------- combining
def combine(q: Question, answers: list[tuple[object, float]]):
    """Weighted average of the answers, then the safety margins."""
    if not answers:
        raise BadAnswer("no answer to combine")
    total = sum(w for _, w in answers)
    if q.kind == "binary":
        low, high = config.BINARY_RANGE
        return round(min(high, max(low, sum(a * w for a, w in answers) / total)), 4)
    if q.kind == "multiple_choice":
        mean = {o: sum(a[o] * w for a, w in answers) / total for o in q.options}
        return with_floor(mean, config.OPTION_FLOOR)
    curves = [a for a, _ in answers]
    mean_curve = [sum(c[i] * w for c, (_, w) in zip(curves, answers)) / total
                  for i in range(len(curves[0]))]
    return average_cdfs([_open_tails(mean_curve, q.scale)], q.scale)


def _open_tails(curve: list[float], scale: Scale) -> list[float]:
    """Keep at least 1% beyond each open bound: a surprise there costs a lot."""
    low = max(curve[0], config.OPEN_TAIL) if scale.open_low else 0.0
    high = min(curve[-1], 1 - config.OPEN_TAIL) if scale.open_high else 1.0
    if high <= low:
        return curve
    span = curve[-1] - curve[0]
    if span <= 1e-9:
        return curve
    return [low + (v - curve[0]) * (high - low) / span for v in curve]


def with_floor(chances: dict[str, float], most: float) -> dict[str, float]:
    """Every option keeps a little probability; the values are rounded and add up to exactly 1."""
    n = len(chances)
    floor = max(0.001, min(most, 0.06 / n))     # with many options, 1% each would cost the favourite a lot
    out = {k: floor + (1 - n * floor) * v for k, v in chances.items()}
    top = max(out, key=out.get)
    out = {k: round(v, 6) for k, v in out.items()}
    out[top] = round(1 - sum(v for k, v in out.items() if k != top), 6)
    return out


def payload(q: Question, forecast) -> dict:
    if q.kind == "binary":
        return {"probability_yes": forecast}
    if q.kind == "multiple_choice":
        return {"probability_yes_per_category": forecast}
    return {"continuous_cdf": forecast}


def summary(q: Question, forecast) -> str:
    """The forecast in words, for the comment that must go with it."""
    if q.kind == "binary":
        return f"{forecast:.1%} Yes"
    if q.kind == "multiple_choice":
        return "; ".join(f"{k}: {v:.1%}" for k, v in forecast.items())
    parts = []
    for p in (0.05, 0.25, 0.5, 0.75, 0.95):
        value = quantile(forecast, q.scale, p)
        shown = ("below the range" if p < forecast[0] else "above the range") if value is None \
            else f"{value:.6g}"
        parts.append(f"{p:.0%}: {shown}")
    text = "percentiles " + ", ".join(parts)
    if q.scale.open_low:
        text += f"; below the range: {forecast[0]:.1%}"
    if q.scale.open_high:
        text += f"; above the range: {1 - forecast[-1]:.1%}"
    return text


@dataclass
class Opinion:
    model: str
    weight: float
    answer: object
    text: str
    cost: float = 0.0


def headline(q: Question, forecast) -> str:
    return f"**Forecast: {summary(q, forecast)}**"


def comment(q: Question, forecast, opinions: list[Opinion], tier: str) -> str:
    parts = [headline(q, forecast),
             f"Automated forecast, no human involved. Weighted average of {len(opinions)} model(s) that "
             f"researched the question independently ({tier} tier)."]
    for o in opinions:
        parts.append(f"### {o.model} (weight {o.weight:g}): {summary(q, o.answer)}\n{o.text.strip()[:20000]}")
    return "\n\n".join(parts)
