"""Read questions from Metaculus and post forecasts, one per question, with a private comment."""
from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .distribution import Scale

API = "https://www.metaculus.com/api"
TYPES = ("binary", "multiple_choice", "numeric", "discrete")
COMMENT_LIMIT = 140_000                   # the server accepts 150,000 characters


class MetaculusError(Exception):
    """A refused or failed request. `passing` tells that the same request may work later."""

    def __init__(self, message: str, status: int | None = None, passing: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.passing = passing


@dataclass
class Question:
    id: int
    post_id: int
    kind: str
    title: str
    background: str
    criteria: str
    fine_print: str
    opened: datetime | None
    deadline: datetime | None             # the forecast counts only if posted before this
    closes: datetime | None               # when Metaculus stops accepting forecasts
    resolves: datetime | None
    already_forecast: bool
    options: list[str] = field(default_factory=list)
    unit: str = ""
    scale: Scale | None = None

    @property
    def url(self) -> str:
        return f"https://www.metaculus.com/questions/{self.post_id}/"

    def seconds_left(self, now: datetime) -> float:
        return 1e9 if self.deadline is None else (self.deadline - now).total_seconds()

    def values(self) -> list[float]:
        """Discrete questions: the possible values, one per step of the grid."""
        if self.scale is None:
            return []
        n = self.scale.steps
        return [round(self.scale.to_value((i + 0.5) / n), 9) for i in range(n)]


def parse_time(text) -> datetime | None:
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def supported(post: dict) -> bool:
    data = post.get("question")
    return isinstance(data, dict) and data.get("type") in TYPES


def parse_post(post: dict) -> Question | None:
    """None when the post is not a question this bot can forecast, or cannot be read."""
    try:
        return _parse(post) if supported(post) else None
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def _parse(post: dict) -> Question | None:
    data = post["question"]
    opened = parse_time(data.get("open_time"))
    ends = [parse_time(data.get(k)) for k in
            ("scheduled_close_time", "actual_close_time", "spot_scoring_time")]
    ends = [e for e in ends if e is not None and (opened is None or e > opened)]
    latest = (data.get("my_forecasts") or {}).get("latest") or {}
    scaling = data.get("scaling") or {}
    scale = None
    if data["type"] in ("numeric", "discrete"):
        low, high = scaling.get("range_min"), scaling.get("range_max")
        if low is None or high is None:
            return None
        steps = data.get("inbound_outcome_count") or scaling.get("inbound_outcome_count") or 200
        open_low, open_high = data.get("open_lower_bound"), data.get("open_upper_bound")
        zero = scaling.get("zero_point")
        scale = Scale(float(low), float(high),
                      bool(scaling.get("open_lower_bound") if open_low is None else open_low),
                      bool(scaling.get("open_upper_bound") if open_high is None else open_high),
                      None if zero is None else float(zero), int(steps))
    return Question(
        id=int(data["id"]), post_id=int(post["id"]), kind=data["type"],
        title=str(data.get("title") or post.get("title") or ""),
        background=str(data.get("description") or ""),
        criteria=str(data.get("resolution_criteria") or ""),
        fine_print=str(data.get("fine_print") or ""),
        opened=opened, deadline=min(ends) if ends else None,
        closes=parse_time(data.get("scheduled_close_time")),
        resolves=parse_time(data.get("scheduled_resolve_time")),
        already_forecast=latest.get("forecast_values") is not None,
        options=[str(o) for o in data.get("options") or []],
        unit=str(data.get("unit") or ""), scale=scale)


class Metaculus:
    def __init__(self, token: str, api: str = API, spacing: float = 2.0, pause: float = 4.0) -> None:
        self._token = token.strip()
        self._api = api
        self._spacing = spacing             # seconds between two requests, to stay polite
        self.pause = pause                  # first wait after a failure
        self._lock = threading.Lock()
        self._last = 0.0

    def _once(self, method: str, path: str, params: list | None, body) -> tuple[int, object, float]:
        with self._lock:
            wait = self._last + self._spacing - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
        url = self._api + path + ("?" + urllib.parse.urlencode(params) if params else "")
        request = urllib.request.Request(
            url, data=None if body is None else json.dumps(body).encode(), method=method,
            headers={"Authorization": f"Token {self._token}", "Accept-Language": "en",
                     "Content-Type": "application/json", "Accept": "application/json",
                     "User-Agent": "metaculus-forecasting-bot"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw, status, retry = response.read(), response.status, 0.0
        except urllib.error.HTTPError as error:
            raw, status = error.read(), error.code
            try:
                retry = min(60.0, float(error.headers.get("Retry-After") or 0))
            except ValueError:
                retry = 0.0
        try:
            data: object = json.loads(raw) if raw else {}
        except ValueError:
            data = raw[:300].decode("utf-8", "replace")
        return status, data, retry

    def _call(self, method: str, path: str, params: list | None = None, body=None, tries: int = 4):
        """GET requests are repeated freely; the caller decides for POST requests."""
        failure = MetaculusError("no attempt made", passing=True)
        for attempt in range(tries):
            wait = min(60.0, self.pause * 2**attempt)
            try:
                status, data, retry = self._once(method, path, params, body)
            except (OSError, http.client.HTTPException) as error:
                failure = MetaculusError(f"network: {type(error).__name__}", None, True)
            else:
                page = isinstance(data, str)        # a web page instead of data: not from the API itself
                if status < 300 and not page:
                    return data
                # The protection in front of the site answers for itself, not for Metaculus.
                if page or (isinstance(data, dict) and data.get("cloudflare_error")):
                    failure = MetaculusError(f"{status}, an answer that does not come from Metaculus", status,
                                             status < 300 or status in (403, 429) or status >= 500)
                else:
                    failure = MetaculusError(f"{status} {str(data)[:300]}", status,
                                             status >= 500 or status == 429)
                if not failure.passing:
                    break
                wait = max(wait, retry)
            if attempt + 1 < tries:
                time.sleep(wait)
        raise failure

    # ------------------------------------------------------------ reading
    def account(self) -> dict:
        data = self._call("GET", "/users/me/")
        return data if isinstance(data, dict) else {}

    def posts(self, slugs: list[str], status: str, most: int = 200) -> list[dict]:
        """Posts of these tournaments, with this account's own forecasts."""
        found: dict[int, dict] = {}
        for offset in range(0, most, 100):
            params = [("tournaments", s) for s in slugs]
            params += [("statuses", status), ("forecast_type", ",".join(TYPES)),
                       ("with_cp", "true"), ("include_descriptions", "true"),
                       ("order_by", "-scheduled_close_time" if status != "open" else "scheduled_close_time"),
                       ("limit", 100), ("offset", offset)]
            page = self._call("GET", "/posts/", params, tries=8)
            results = page.get("results") if isinstance(page, dict) else None
            if not isinstance(results, list):
                raise MetaculusError("the list of questions has an unknown format")
            for post in results:
                found[post["id"]] = self._with_own_forecasts(post)
            if len(results) < 100:
                break
        return list(found.values())

    def question(self, post_id: int) -> Question | None:
        post = self._call("GET", f"/posts/{post_id}/", [("with_cp", "true")], tries=2)
        if not isinstance(post, dict):
            raise MetaculusError("the question has an unknown format")
        return parse_post(self._with_own_forecasts(post))

    @staticmethod
    def _with_own_forecasts(post: dict) -> dict:
        """Without this field the bot would believe that nothing is forecast, and pay again at every run."""
        if supported(post) and not isinstance(post["question"].get("my_forecasts"), dict):
            raise MetaculusError("this account's own forecasts are not visible")
        return post

    # ------------------------------------------------------------ writing
    def submit(self, question: Question, payload: dict, text: str, short: str) -> None:
        """Post the forecast and its private comment together: both are saved, or neither is.

        One attempt only: after an unclear failure, the caller looks before sending again.
        """
        forecast = {"question": question.id, "probability_yes": None,
                    "probability_yes_per_category": None, "continuous_cdf": None, **payload}
        for words in (text, short):
            comment = {"on_post": question.post_id, "text": words[:COMMENT_LIMIT],
                       "is_private": True, "included_forecast": True}
            try:
                self._call("POST", "/questions/bulk-forecast-comment/", tries=1,
                           body={"forecasts": [forecast], "comments": [comment]})
                return
            except MetaculusError as error:
                if error.status == 400 and "already closed" in str(error):
                    raise MetaculusError("the question is closed", 405) from None
                if error.status != 400 or words is short:
                    raise
                # Perhaps the text of the comment is the problem: try once more with one line.
