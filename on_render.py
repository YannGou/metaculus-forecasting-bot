#!/usr/bin/env python3
"""Run the bot as a cron job on render.com.

    python3 -B on_render.py

GitHub Actions does not use this file. Never let the bot run in two places at once: both would pay for
the same questions.

Environment variables of the cron job (a change is applied by the next deploy only):

    BOT_MODE              off     nothing (this is the default)
                          alarm   fail on purpose, to see whether Render's e-mail arrives
                          check   verify the two keys; spends nothing
                          test    forecast one unscored question of each type, once a day at most
                          run     forecast the open questions
    METACULUS_TOKEN       the token of the bot account
    OPENROUTER_API_KEY    the key that pays for the AI models
    MEMORY_URL            internal address (redis://...) of a free Render Key Value instance

A cron job keeps nothing from one run to the next: what the bot must remember goes to that instance.
Render sends an e-mail when a run ends with an error. So the exit code is 1 only when there is something
to tell the owner, once a day at most for each kind of problem; the log of the run says what it is. The
modes `alarm` and `check` are started by hand: with them, anything wrong makes every run fail.
"""
from __future__ import annotations

import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import bot
from forecaster import config

DAY = 24 * 3600
LIMIT_SECONDS = 90 * 60                    # the bot stops itself long before; this is for a run that hangs
FAILURES_IN_A_ROW = 3                      # one failed run may be bad luck
MAIL_HOUR = 8                              # UTC, for the days when nothing can be remembered
MODES = ("off", "alarm", "check", "test", "run")
MEMORY = "the memory of the bot (Key Value instance, MEMORY_URL)"


class Memory:
    """The few commands of the Redis protocol that are needed."""

    def __init__(self, url: str, pause: float = 5) -> None:
        where = urlsplit(url)
        self.address = where.hostname or "", where.port or 6379
        self.pause = pause

    def ask(self, *words: str) -> str | None:
        """Send one command. The instance may be restarting: insist a little."""
        if not self.address[0]:
            raise OSError("no address")
        for wait in (self.pause, 3 * self.pause, None):
            try:
                return self._ask([word.encode() for word in words])
            except OSError:
                if wait is None:
                    raise
                time.sleep(wait)

    def _ask(self, words: list[bytes]) -> str | None:
        with socket.create_connection(self.address, timeout=10) as line, line.makefile("rb") as answer:
            line.sendall(b"*%d\r\n" % len(words) + b"".join(b"$%d\r\n%s\r\n" % (len(w), w) for w in words))
            first = answer.readline().rstrip(b"\r\n")
            kind, rest = first[:1], first[1:]
            if kind == b"+":
                return rest.decode()
            if first == b"$-1":            # no such value, or a condition that is not met
                return None
            if kind == b"$":
                text = answer.read(int(rest))
                if len(text) == int(rest):
                    return text.decode()
        raise OSError("unexpected answer from the memory")

    def load(self) -> dict:
        try:
            data = json.loads(self.ask("GET", "bot") or "{}")
        except ValueError:
            data = {}
        return data if isinstance(data, dict) else {}

    def save(self, data: dict) -> None:
        self.ask("SET", "bot", json.dumps(data))

    def first_today(self, what: str) -> bool:
        """True once a day at most, whatever happens afterwards, and never without an answer."""
        try:
            return self.ask("SET", what, "done", "NX", "EX", str(DAY)) is not None
        except OSError:
            return False


def kind(text: str) -> str:
    """A problem without its links and numbers: ten missed questions are one problem, told once a day."""
    return re.split(r"https?:|\d", text)[0]


def read(name: str) -> str:
    try:
        return Path(name).read_text(encoding="utf-8")
    except OSError:
        return ""


def attempt(program, mode: str) -> int:
    """The exit code of the bot. A crash is a failure like another: told once a day, not at every run."""
    try:
        return program(["bot.py", mode])
    except Exception:
        traceback.print_exc()
        return 1


def main(memory: Memory | None = None, program=bot.main, now: float | None = None) -> int:
    memory = memory or Memory(os.environ.get("MEMORY_URL", "").strip())
    mode = os.environ.get("BOT_MODE", "").strip().lower() or "off"
    now = time.time() if now is None else now
    today = datetime.fromtimestamp(now, timezone.utc)
    over = today >= config.SEASON.last_day
    print(f"Mode: {mode}")
    if mode == "off" and not over:
        return 0

    problems, reminders, idle = [], [], False
    try:
        past, known = memory.load(), True
        print("Memory: it answers")
    except OSError:                        # forecasting matters more than remembering
        past, known = {}, False
        problems.append(f"{MEMORY} does not answer")

    if mode == "run":
        os.environ["BOT_STATE"] = past.get("state", "")
        past["failures"] = past.get("failures", 0) + 1 if attempt(program, "run") else 0
        past["state"] = read(bot.STATE_FILE) or past.get("state", "")
        problems += [line.removeprefix("- ") for line in read(bot.ALERT_FILE).splitlines() if line.strip()]
        if past["failures"] >= FAILURES_IN_A_ROW and not problems:
            problems.append("several runs in a row have failed")
    elif mode == "check":
        if attempt(program, "check"):
            problems.append("the check found a problem")
    elif mode == "test":                   # it is paid: without memory, the timer could start it for ever
        if not memory.first_today("test"):
            print("The test is not started: it needs the memory, and runs once a day at most.")
            idle = True
        elif attempt(program, "test"):
            problems.append("the test found a problem")
    elif mode == "alarm":
        problems.append("this is only a test of the alarm")
    elif mode != "off":
        problems.append(f"BOT_MODE must be one of: {', '.join(MODES)}")
    if mode in ("check", "test") and (idle or config.PRACTICE.first_day <= today and not over):
        reminders.append(f"BOT_MODE is still {mode}: no question of the tournament is forecast")
    if over:
        reminders.append("the season is over: delete this cron job, Render charges for it every month")

    mailed = {text: when for text, when in past.get("mailed", {}).items() if now - when < DAY}
    new = [text for text in problems + reminders if kind(text) not in mailed]
    try:
        if not known:                      # never replace a content that could not be read
            raise OSError
        memory.save({**past, "mailed": {**mailed, **dict.fromkeys(map(kind, new), now)}})
    except OSError:                        # what was already mailed is not known: once a day, at a fixed time
        if known:
            problems.append(f"{MEMORY} cannot be written")
        hour, minute = divmod(int(now) % DAY // 60, 60)
        new = problems + reminders if hour == MAIL_HOUR and minute < 15 else []
    if mode in ("alarm", "check"):         # started by hand: a run with a problem never looks good
        new += problems
    for text in problems + reminders:
        print(f"{'TO THE OWNER' if text in new else 'Already told, or told later'}: {text}")
    if problems:
        print("After a correction: Manual Deploy > Deploy latest commit, then Trigger Run, and read the log of "
              "that run. A problem already told does not make a run fail again on the same day.")
    return 1 if new else 0


if __name__ == "__main__":
    os.chdir(tempfile.mkdtemp())           # for the files of the bot
    watchdog = threading.Timer(LIMIT_SECONDS, os._exit, (1,))
    watchdog.daemon = True
    watchdog.start()
    status = main()
    sys.stdout.flush()
    os._exit(status)                       # a stalled network thread must not keep the run alive
