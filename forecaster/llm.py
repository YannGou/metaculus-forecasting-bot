"""Calls to AI models through OpenRouter, with hard limits on time and money.

Answers are streamed: a long answer keeps the connection alive, a dead connection is noticed, and
closing it when the time is up stops the bill with most providers.
"""
from __future__ import annotations

import contextlib
import http.client
import json
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

API = "https://openrouter.ai/api/v1"
EARLY_SECONDS = 20                          # a call that ends with an error sooner has cost next to nothing


class ModelError(Exception):
    """This call failed; another model or a later attempt may work."""

    passing = True

    def __init__(self, message: str, cost: float = 0.0, unpriced: int = 0) -> None:
        super().__init__(message)
        self.cost = cost                    # what the failed call was billed, as far as known
        self.unpriced = unpriced            # answers lost before their price arrived: probably billed too


class OutOfMoney(Exception):
    """The key or the account cannot pay any more: stop everything."""


class BadKey(Exception):
    """The key is missing, wrong or disabled."""


@dataclass
class Reply:
    text: str
    cost: float
    model: str
    finish: str
    searches: int = 0
    unpriced: int = 0                      # earlier attempts cut before their price arrived
    usage: object = None                   # what OpenRouter counted, all steps together


@dataclass
class KeyStatus:
    limit: float | None
    remaining: float | None
    used: float
    resets: str | None


class OpenRouter:
    def __init__(self, key: str, api: str = API, pause: float = 2.0, silence: float = 120) -> None:
        self._key = key.strip()
        self._api = api
        self._silence = silence             # longest wait without receiving anything, in seconds
        self._pause = pause                 # first wait between attempts, in seconds
        self._lock = threading.Lock()
        self.spent = 0.0

    # ------------------------------------------------------------ transport
    def _request(self, path: str, body: dict | None, deadline: float, silence: float) -> dict:
        request = urllib.request.Request(
            self._api + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        silence = max(1.0, min(silence, deadline - time.monotonic()))
        begun = 0                           # 1 once the service has accepted a call to a model
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=silence) as response:
                status, headers, begun = response.status, response.headers, int(body is not None)
                _limit(response, min(silence, deadline - time.monotonic()))
                if "event-stream" in (headers.get("Content-Type") or ""):
                    data = _read_stream(response, deadline, silence)
                else:
                    data = _as_dict(response.read())
        except urllib.error.HTTPError as error:
            status, headers, data = error.code, error.headers, _as_dict(_body(error))
        except TimeoutError as error:
            if body is not None:            # the model may still be working: a second call is paid too
                raise ModelError("no reply in time", unpriced=begun) from error
            raise _Retry("no reply in time") from error
        except (OSError, http.client.HTTPException) as error:
            if body is not None and isinstance(getattr(error, "reason", None), TimeoutError):
                raise ModelError("no reply in time") from error
            raise _Retry(f"network: {type(error).__name__}", unpriced=begun) from error
        cost = _cost(data)
        with self._lock:
            self.spent += cost
        error = data.get("error")
        choices = data.get("choices")
        if not error and isinstance(choices, list) and choices and isinstance(choices[0], dict):
            error = choices[0].get("error")
        if status < 400 and not error:
            if not data:
                raise _Retry("unreadable reply", unpriced=begun)
            if data.get("cut"):
                raise _Retry("the answer was cut before its end", cost=cost, unpriced=0 if cost else begun)
            return data
        # An error can also arrive inside a "200 OK" reply. If it comes late, some steps are probably billed.
        late = int(begun and not cost and time.monotonic() - start > EARLY_SECONDS)
        code = status
        message = ""
        metadata: dict = {}
        if isinstance(error, dict):
            message = str(error.get("message", ""))[:200]
            metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
            if status < 400:
                try:
                    code = int(error.get("code"))
                except (TypeError, ValueError):
                    code = 502
        source = " ".join(str(metadata.get(k, "")) for k in ("limit_source", "reason"))
        wait = _wait(headers)
        if code == 401:
            raise BadKey("OpenRouter refuses the key")
        if "weight_exceeds_budget" in source:   # this one request is too large for a new account
            raise ModelError(f"{code} request too large for this account", cost)
        if code == 402 and wait is None and "in_flight" not in source:
            raise OutOfMoney(message or "no credit left")
        if code == 403 and ("key_limit" in source or "key limit" in message.lower()):
            raise OutOfMoney(message or "the key has reached its limit")
        if code in (402, 408, 409, 425, 429) or code >= 500:
            raise _Retry(f"{code} {message}", wait, cost=cost, unpriced=late, begun=begun)
        raise ModelError(f"{code} {message}", cost, late)

    def _attempts(self, path: str, body: dict | None, seconds: float, tries: int = 3,
                  silence: float | None = None, buys: int = 2) -> tuple[dict, float, int]:
        """(reply, dollars lost in failed attempts, answers lost whose price is unknown)."""
        deadline = time.monotonic() + seconds
        reason, lost, unpriced, paid = "no attempt made", 0.0, 0, 0
        for attempt in range(tries):
            if deadline - time.monotonic() <= 0.5:
                break
            try:
                return self._request(path, body, deadline, silence or self._silence), lost, unpriced
            except _Retry as error:
                reason = str(error)
                lost += error.cost
                unpriced += error.unpriced
                paid += max(error.unpriced, error.begun, error.cost > 0)
                wait = error.wait if error.wait is not None else self._pause * 2**attempt
                wait *= 1 + random.random() / 4
                # An answer cut half-way is paid for: do not buy it again and again.
                if paid >= buys or attempt + 1 == tries or time.monotonic() + wait >= deadline:
                    break
                time.sleep(wait)
            except ModelError as error:
                error.cost += lost
                error.unpriced += unpriced
                raise
        raise ModelError(reason, lost, unpriced)

    # ------------------------------------------------------------ public
    def key_status(self) -> KeyStatus:
        data = self._attempts("/key", None, 180, 5)[0].get("data")
        if not isinstance(data, dict):
            raise ModelError("the state of the key has an unknown format")
        return KeyStatus(limit=_number(data.get("limit")),
                         remaining=_number(data.get("limit_remaining")),
                         used=_number(data.get("usage")) or 0.0,
                         resets=data.get("limit_reset"))

    def ask(self, model: str, prompt: str, *, max_tokens: int = 4000, effort: str | None = None,
            tools: list | None = None, stop_tools_when: list | None = None, json_only: bool = False,
            provider: dict | None = None, seconds: float = 600,
            silence: float | None = None, buys: int = 2) -> Reply:
        body: dict = {"model": model, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": max_tokens, "stream": True}
        if effort:
            body["reasoning"] = {"effort": effort, "exclude": True}
        if tools:
            body["tools"] = tools
        if stop_tools_when:
            body["stop_server_tools_when"] = stop_tools_when
        if provider:
            body["provider"] = provider
        if json_only:
            body["response_format"] = {"type": "json_object"}
        data, lost, unpriced = self._attempts("/chat/completions", body, seconds, silence=silence, buys=buys)
        cost = _cost(data) + lost
        try:
            choice = data["choices"][0]
            text = (choice.get("message") or {}).get("content") or ""
            finish = str(choice.get("finish_reason") or "")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ModelError("a reply without any answer", cost, unpriced) from None
        if not isinstance(text, str) or not text.strip():
            raise ModelError(f"empty answer (finish: {finish or 'unknown'}, ${cost:.3f})", cost, unpriced)
        return Reply(text=text, cost=cost, model=str(data.get("model") or model), finish=finish,
                     searches=_searches(data), unpriced=unpriced, usage=data.get("usage"))


def _body(error: urllib.error.HTTPError) -> bytes:
    try:
        return error.read()
    except (OSError, http.client.HTTPException):
        return b""


def _as_dict(raw: bytes) -> dict:
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _read_stream(response, deadline: float, silence: float) -> dict:
    """Put the pieces of a streamed answer together, in the shape of an ordinary reply."""
    text: list[str] = []
    out: dict = {}
    finish, choice_error, complete = None, None, False
    lines = iter(response)
    while True:
        try:
            line = next(lines, None)
        except (OSError, http.client.HTTPException):
            if text and finish:             # the line broke after the end of the answer: keep it
                break
            raise
        if line is None:
            break
        left = deadline - time.monotonic()
        if left <= 0:
            raise ModelError("answer too long to arrive", unpriced=1)
        _limit(response, min(silence, left))
        if not line.startswith(b"data:"):   # blank lines and ": OPENROUTER PROCESSING"
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            complete = True
            break
        piece = _as_dict(payload)
        for name in ("error", "usage", "model"):
            if piece.get(name):
                out[name] = piece[name]
        choices = piece.get("choices")
        for choice in choices if isinstance(choices, list) else []:
            if not isinstance(choice, dict):
                continue
            part = choice.get("delta") or choice.get("message")
            content = part.get("content") if isinstance(part, dict) else None
            if isinstance(content, str):
                text.append(content)
            finish = choice.get("finish_reason") or finish
            choice_error = choice.get("error") or choice_error
    if text or finish or choice_error:
        out["choices"] = [{"message": {"content": "".join(text)}, "finish_reason": finish}]
        if choice_error:
            out["choices"][0]["error"] = choice_error
    if not complete and finish is None and not out.get("error") and not choice_error:
        out["cut"] = True
    return out


def _limit(response, seconds: float) -> None:
    """Longest silence from now on: one that starts late must end at the deadline too."""
    sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
    if sock is not None:
        with contextlib.suppress(OSError):  # already closed: the line being read is the last one
            sock.settimeout(max(0.1, seconds))


def _cost(data: dict) -> float:
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return _number(usage.get("cost")) or 0.0


def _searches(data: dict) -> int:
    """Number of web searches; never a reason to lose an answer that is already paid."""
    try:
        return int(data["usage"]["server_tool_use_details"]["web_search_requests"] or 0)
    except (KeyError, TypeError, ValueError):
        return 0


class _Retry(Exception):
    def __init__(self, message: str, wait: float | None = None, cost: float = 0.0,
                 unpriced: int = 0, begun: int = 0) -> None:
        super().__init__(message)
        self.wait = wait
        self.begun = begun                  # 1 if the error came after the model had begun to work
        self.cost = cost
        self.unpriced = unpriced            # 1 if the model had begun to work, at an unknown price


def _wait(headers) -> float | None:
    """Seconds to wait before the next attempt, if the server says so (two minutes at most)."""
    if headers is None:
        return None
    after = _number(headers.get("Retry-After"))
    if after is None:
        reset = _number(headers.get("X-RateLimit-Reset"))    # milliseconds since 1970
        after = None if reset is None else reset / 1000 - time.time() + 0.5
    return None if after is None else min(120.0, max(0.0, after))


def _number(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def search_tool(engine: str, uses: int) -> dict:
    """Search on a named index: OpenRouter then enforces the number of searches."""
    return {"type": "openrouter:web_search",
            "parameters": {"engine": engine, "max_uses": uses, "max_results": 5,
                           "max_total_results": 5 * uses, "max_characters": 2000}}


def fetch_tool(uses: int) -> dict:
    return {"type": "openrouter:web_fetch",
            "parameters": {"engine": "openrouter", "max_uses": uses, "max_content_tokens": 5000}}
