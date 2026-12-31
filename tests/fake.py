"""Stand-ins for Metaculus and OpenRouter, on this computer only.

The Metaculus part refuses what the real server refuses (rules read in its public source code on
30 December 2026), so a forecast accepted here should be accepted there.
"""
from __future__ import annotations

import json
import re
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

LOREM = "Fact one (1 Feb 2027, https://example.org). Reasoning in a few words."


def question(number: int, kind: str = "binary", **more) -> dict:
    data = {"id": 5000 + number, "type": kind, "title": f"Question {number}?", "status": "open",
            "description": "Some background.", "resolution_criteria": "Resolves Yes if it happens.",
            "fine_print": "", "open_time": "2027-02-01T10:00:00Z",
            "scheduled_close_time": "2027-02-01T13:00:00Z", "actual_close_time": None,
            "spot_scoring_time": "2027-02-01T13:00:00Z",
            "scheduled_resolve_time": "2027-02-20T00:00:00Z", "options": None, "unit": "",
            "scaling": {}, "my_forecasts": {"latest": None, "history": []}}
    if kind == "multiple_choice":
        data["options"] = ["Red", "Blue", "Other"]
    if kind in ("numeric", "discrete"):
        n = 11 if kind == "discrete" else 200
        low, high = (-0.5, 10.5) if kind == "discrete" else (0.0, 100.0)
        data["scaling"] = {"range_min": low, "range_max": high, "zero_point": None,
                           "inbound_outcome_count": n}
        data["inbound_outcome_count"] = n
        data["open_lower_bound"], data["open_upper_bound"] = False, True
    data.update(more)
    return {"id": 9000 + number, "title": data["title"], "question": data}


def server_check(q: dict, item: dict) -> str | None:
    """The validation done by the real server; returns the reason of a refusal."""
    given = {k: item.get(k) for k in ("probability_yes", "probability_yes_per_category", "continuous_cdf")}
    wanted = {"binary": "probability_yes", "multiple_choice": "probability_yes_per_category"}.get(
        q["type"], "continuous_cdf")
    if any(v is not None for k, v in given.items() if k != wanted):
        return "a field of another question type is filled in"
    value = given[wanted]
    if value is None:
        return "empty forecast"
    if q["type"] == "binary":
        return None if 0.001 <= value <= 0.999 else "probability out of bounds"
    if q["type"] == "multiple_choice":
        if set(value) != set(q["options"]):
            return "wrong options"
        if any(not 0.001 <= v <= 0.999 for v in value.values()):
            return "option out of bounds"
        return None if abs(sum(value.values()) - 1) <= 1e-5 else "options do not add up to 1"
    n = q["inbound_outcome_count"]
    if len(value) != n + 1:
        return "wrong number of points"
    cdf = [round(v, 10) for v in value]
    steps = [round(b - a, 9) for a, b in zip(cdf, cdf[1:])]
    if min(steps) < round(0.01 / n, 9):
        return "step too small"
    if max(steps) > 0.2 * 200 / n:
        return "step too large"
    if q["open_lower_bound"]:
        if cdf[0] < 0.001:
            return "too little below the range"
    elif cdf[0] != 0:
        return "must start at 0"
    if q["open_upper_bound"]:
        if cdf[-1] > 0.999:
            return "too little above the range"
    elif cdf[-1] != 1:
        return "must end at 1"
    return None


def as_stream(data: dict) -> bytes:
    """The same reply cut into small events, with comments and blank lines as OpenRouter sends them."""
    out = [b": OPENROUTER PROCESSING", b""]

    def event(piece: dict) -> None:
        out.extend((b"data: " + json.dumps(piece).encode(), b""))
    for choice in data.get("choices", []):
        text = choice["message"]["content"]
        for i in range(0, len(text), 40):
            event({"model": data.get("model"), "choices": [{"delta": {"content": text[i:i + 40]}}]})
        end = {"delta": {"content": ""}, "finish_reason": choice.get("finish_reason")}
        if choice.get("error"):
            end["error"] = choice["error"]
        event({"choices": [end]})
    if data.get("error"):
        event({"error": data["error"], "choices": []})
    if data.get("usage"):
        event({"choices": [], "usage": data["usage"]})
    if not data.get("cut"):
        out.extend((b"data: [DONE]", b""))
    return b"\n".join(out) + b"\n"


FIELDS = {"model", "messages", "max_tokens", "stream", "reasoning", "tools", "stop_server_tools_when",
          "provider", "response_format"}


class World:
    """What both services know and do; tests change it to cause trouble."""

    def __init__(self, posts: dict[str, list[dict]]) -> None:
        self.posts = posts                  # tournament -> posts
        self.forecasts: list[tuple[int, dict]] = []
        self.comments: list[dict] = []
        self.calls: list[dict] = []         # bodies sent to the models
        # enough on 1 February for the tier "economy", not for "full"
        self.key = {"limit": 42, "limit_remaining": 42.0, "usage": 0.0, "limit_reset": None}
        self.me = {"id": 1, "username": "a-bot", "is_bot": True, "is_primary_bot": True}
        self.answer = default_answer        # body -> text
        self.cost = 0.01
        self.trouble = lambda service, method, path, body, count: None
        self.count: dict[str, int] = {}
        self.lock = threading.Lock()

    def find(self, post_id: int) -> dict | None:
        return next((p for ps in self.posts.values() for p in ps if p["id"] == post_id), None)

    # ------------------------------------------------------------ Metaculus
    def metaculus(self, method: str, path: str, query: dict, body, token: str):
        if token != "Token good-token":
            return 403, {"detail": "Authentication credentials were not provided."}
        if path == "/users/me/":
            return 200, self.me
        if path == "/posts/":
            if unknown := [slug for slug in query["tournaments"] if slug not in self.posts]:
                return 400, {"tournaments": [f"{unknown[0]} does not exist"]}
            wanted = query.get("statuses", ["open"])[0]
            found = [p for slug in query["tournaments"] for p in self.posts.get(slug, [])
                     if (p.get("question") or {}).get("status", "open") == wanted]
            offset, limit = int(query["offset"][0]), min(100, int(query["limit"][0]))
            results = json.loads(json.dumps(found[offset:offset + limit]))
            if query.get("with_cp") != ["true"]:
                for p in results:
                    if p.get("question"):
                        p["question"]["my_forecasts"] = None
            return 200, {"next": "always-there", "results": results}
        if m := re.fullmatch(r"/posts/(\d+)/", path):
            post = self.find(int(m.group(1)))
            return (200, post) if post else (404, {"detail": "Not found."})
        if path == "/questions/bulk-forecast-comment/" and method == "POST":
            errors, todo = [], []
            for item in body["forecasts"]:
                post = next((p for ps in self.posts.values() for p in ps
                             if p.get("question") and p["question"]["id"] == item["question"]), None)
                if post is None:
                    errors.append(f"Question {item['question']} does not exist.")
                elif post["question"]["status"] != "open":
                    errors.append(f"Question {item['question']} is already closed to forecasting.")
                elif reason := server_check(post["question"], item):
                    errors.append(reason)
                else:
                    todo.append((post, item))
            for comment in body["comments"]:
                if self.find(comment["on_post"]) is None or not comment["text"].strip():
                    errors.append("bad comment")
                if len(comment["text"]) > 150_000:
                    errors.append("Ensure this field has no more than 150000 characters.")
                if not comment["is_private"]:
                    errors.append("Comment 0: only private comments are allowed in bulk submissions.")
            if errors:
                return 400, errors
            for post, item in todo:
                post["question"]["my_forecasts"] = {"latest": {"forecast_values": [0.5, 0.5]}}
                self.forecasts.append((post["id"], item))
            self.comments += body["comments"]
            return 201, {}
        return 404, {"detail": "unknown address " + path}

    # ------------------------------------------------------------ OpenRouter
    def openrouter(self, method: str, path: str, body, token: str):
        if token != "Bearer good-key":
            return 401, {"error": {"code": 401, "message": "No auth credentials found"}}
        if path == "/key":
            return 200, {"data": dict(self.key)}
        if path == "/chat/completions":
            if unknown := set(body) - FIELDS:
                return 400, {"error": {"code": 400, "message": f"unknown fields {unknown}"}}
            with self.lock:
                self.calls.append(body)
                self.key["usage"] += self.cost
                self.key["limit_remaining"] -= self.cost
            searches = 2 if body.get("tools") else 0
            return 200, {"model": body["model"],
                         "choices": [{"finish_reason": "stop", "message": {"content": self.answer(body)}}],
                         "usage": {"cost": self.cost,
                                   "server_tool_use_details": {"web_search_requests": searches}}}
        return 404, {"error": {"code": 404, "message": "unknown address"}}


def default_answer(body: dict) -> str:
    """A sensible answer to whatever the prompt asks."""
    prompt = body["messages"][-1]["content"]
    if '"queries"' in prompt:
        return '{"queries": ["red balloon", "blue balloon"]}'
    if "probability_percent" in prompt:
        return LOREM + '\n```json\n{"probability_percent": 30}\n```'
    if "probabilities_percent" in prompt:
        return LOREM + '\n```json\n{"probabilities_percent": {"Red": 70, "Blue": 25, "Other": 5}}\n```'
    if "values_percent" in prompt:
        return LOREM + '\n```json\n{"values_percent": {"2": 30, "3": 40, "4": 25}, "above_percent": 5}\n```'
    return LOREM + ('\n```json\n{"percentiles": {"2.5": 10, "10": 18, "25": 26, "50": 35, "75": 46, '
                    '"90": 58, "97.5": 74}}\n```')


class Servers:
    """Both services behind one local address."""

    def __init__(self, world: World) -> None:
        self.world = world
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self, method: str) -> None:
                parts = urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                service, path = parts.path[1:3], parts.path[3:]
                name = f"{service} {method} {path}"
                with world.lock:
                    world.count[name] = count = world.count.get(name, 0) + 1
                reply = world.trouble(service, method, path, body, count)
                after = None
                if callable(reply):         # do the work, then answer something else
                    after, reply = reply, None
                if reply is None:
                    token = self.headers.get("Authorization", "")
                    if service == "mc":
                        reply = world.metaculus(method, path, parse_qs(parts.query), body, token)
                    else:
                        reply = world.openrouter(method, path, body, token)
                if after is not None:
                    reply = after(reply)
                status, data, *headers = reply
                if callable(data):          # a stream sent piece by piece; it may stop anywhere
                    return self._pieces(status, data)
                raw = data if isinstance(data, bytes) else json.dumps(data).encode()
                streamed = (isinstance(body, dict) and body.get("stream") and status == 200
                            and isinstance(data, dict))
                if streamed:
                    raw = as_stream(data)
                try:
                    self.send_response(status)
                    kind = "text/event-stream" if streamed or raw.startswith(b"data:") else "application/json"
                    self.send_header("Content-Type", kind)
                    for key, value in (headers[0] if headers else {}).items():
                        self.send_header(key, value)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError:
                    pass

            def _pieces(self, status, pieces) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for piece in pieces():
                        self.wfile.write(piece)
                        self.wfile.flush()
                except ConnectionResetError:    # raised by the test: cut the line without a goodbye
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    self.connection.close()
                except OSError:
                    pass

            def do_GET(self):
                self._serve("GET")

            def do_POST(self):
                self._serve("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.metaculus, self.openrouter = base + "/mc", base + "/or"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
