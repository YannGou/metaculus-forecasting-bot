#!/usr/bin/env python3
"""Forecasting bot for the Metaculus FutureEval tournaments.

    python3 bot.py check     verify the two keys; sends no forecast and spends nothing
    python3 bot.py price     one short web search by the main model (2 or 3 cents), to read its real price
    python3 bot.py test      forecast one question of each type in the unscored testing area
    python3 bot.py run       forecast every open tournament question not forecast yet

Needs METACULUS_TOKEN and OPENROUTER_API_KEY in the environment. Standard library only.
The printed log is public on GitHub: it never shows a forecast, a key or a model's answer.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from forecaster import answers, budget, config, pipeline
from forecaster.llm import BadKey, ModelError, OpenRouter, OutOfMoney, search_tool
from forecaster.metaculus import TYPES, Metaculus, MetaculusError, Question, parse_post, supported

ALERT_FILE = "alert.txt"                   # the workflow turns this file into a GitHub issue
STATE_FILE = "state.json"                  # handed to the next run by the workflow


class Setup(Exception):
    """Something the owner has to fix."""


def figures(value, many: int) -> list | None:
    """Numbers kept by the last run, or None if they are damaged."""
    good = isinstance(value, list) and len(value) == many \
        and all(isinstance(v, (int, float)) and 0 <= v < 1e11 for v in value)
    return value if good else None


class State:
    """The little that one run tells the next one. Losing it is harmless."""

    def __init__(self, text: str = "") -> None:
        try:
            data = json.loads(text) if text else {}
        except ValueError:
            data = {}
        data = data if isinstance(data, dict) else {}
        tries = data.get("tries")
        self.tries = {str(k): v for k, v in tries.items() if isinstance(v, int)} \
            if isinstance(tries, dict) else {}                 # post -> paid attempts that failed
        told = data.get("told")
        self.told = [t for t in told if isinstance(t, int)] if isinstance(told, list) else []
        self.down, self.weak, self.bare, self.slow = (
            data[k] if isinstance(data.get(k), int) else 0 for k in ("down", "weak", "bare", "slow"))
        # questions, dollars paid, dollars planned
        self.bill = figures(data.get("bill"), 3) or [0, 0.0, 0.0]
        # forecasts posted, questions missed, start of the count, last forecast (times in seconds)
        self.total = figures(data.get("total"), 4) or [0, 0, 0, 0]

    def text(self) -> str:
        return json.dumps({"tries": dict(list(self.tries.items())[-200:]), "told": self.told[-1000:], "down": self.down,
                           "weak": self.weak, "bare": self.bare, "slow": self.slow, "bill": self.bill, "total": self.total})

    def so_far(self) -> str:
        """One line to see in a few seconds whether the bot does its work."""
        posted, missed, *times = self.total
        since, last = (f"{datetime.fromtimestamp(t, timezone.utc):%d %b %H:%M}" for t in times)
        return f"So far, since {since} UTC: {posted} posted, {missed} missed, last forecast " + (last if times[1] else "none")

    def try_queue(self) -> bool:
        """Ask the half-price queue? Not while it only wastes time and money, except once in a while, to see."""
        if self.slow < config.SLOW_QUESTIONS:
            return True
        self.slow += 1
        return self.slow % config.QUEUE_AGAIN == 0

    def queue_did(self, answered: bool | None) -> None:
        if answered:
            self.slow = 0
        elif answered is False and self.slow < config.SLOW_QUESTIONS:
            self.slow += 1


class Bot:
    def __init__(self, metaculus: Metaculus, llm: OpenRouter, clock=None, reader=None,
                 state: State | None = None) -> None:
        self.metaculus = metaculus
        self.llm = llm
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.reader = reader
        self.state = state or State()
        self.alerts: list[str] = []
        self.posted = 0
        self.failed = 0
        self.planned = 0.0                 # expected cost of what was posted
        self.outage = False                # Metaculus or OpenRouter did not answer
        self.halt = False                  # refused by Metaculus or out of money: start nothing more
        self._start = time.monotonic()
        self._key: tuple[float, float, float] | None = None
        self._lock = threading.Lock()

    def say(self, text: str) -> None:
        print(f"{self.clock():%H:%M:%S} {text}", flush=True)

    def alert(self, text: str) -> None:
        with self._lock:
            if text not in self.alerts:
                self.alerts.append(text)

    def trouble(self, error: Exception, where: str) -> None:
        """Report an error that stopped something. Nothing may fail in silence."""
        self.failed += 1
        if isinstance(error, (MetaculusError, ModelError, OutOfMoney, BadKey)):
            self.say(f"{where} stopped: {hide(error)}")
        else:
            # The log is public: only the type and the place of an unexpected error.
            place = traceback.extract_tb(error.__traceback__)[-1]
            self.say(f"{where} stopped: unexpected {type(error).__name__} "
                     f"({os.path.basename(place.filename)}, line {place.lineno})")
        if isinstance(error, OutOfMoney):
            self.alert("OpenRouter refuses to pay: no credit left or key limit reached")
        elif isinstance(error, BadKey):
            self.alert("OPENROUTER_API_KEY is refused")
        elif getattr(error, "passing", False):
            self.outage = True             # an alert follows only if the next runs fail too
        elif isinstance(error, MetaculusError) and error.status in (401, 403):
            self.alert("Metaculus refuses this account or its token (METACULUS_TOKEN)")
        elif isinstance(error, MetaculusError):
            self.alert(f"Metaculus gave an unexpected answer ({error.status or hide(error)}); see the log")
        else:
            self.alert(f"the bot met an unexpected error ({type(error).__name__}); see the log")

    # ------------------------------------------------------------ checks
    def money(self) -> tuple[float, float]:
        """(left on the key, already used). Refuses a key that has no spending limit."""
        try:
            key = self.llm.key_status()
        except BadKey as error:
            raise Setup(f"OPENROUTER_API_KEY: {error}") from None
        except ModelError:
            if self._key is None:
                raise
            left, used, spent = self._key  # the last reading, less what was spent since
            since = self.llm.spent - spent
            return left - since, used + since
        if key.limit is None or key.remaining is None:
            raise Setup("the OpenRouter key has no spending limit: add one (see README)")
        if key.resets:
            raise Setup("the spending limit of the OpenRouter key resets by itself: set it to never reset")
        if key.limit > config.SEASON_CAP_USD:
            raise Setup(f"the OpenRouter key allows more than ${config.SEASON_CAP_USD:.0f}: lower its limit")
        self._key = key.remaining, key.used, self.llm.spent
        return key.remaining, key.used

    def account(self) -> None:
        try:
            me = self.metaculus.account()
        except MetaculusError as error:
            if error.status in (401, 403) and not error.passing:
                raise Setup("METACULUS_TOKEN is refused") from None
            raise
        if me.get("is_bot") is False:
            raise Setup("METACULUS_TOKEN belongs to a human account: use the token of the bot")
        if me.get("is_primary_bot") is False:
            raise Setup("this bot is not the primary bot of its owner: it would not be ranked")

    # ------------------------------------------------------------ one question
    def handle(self, q: Question, practice: bool, trial: bool = False) -> None:
        start = time.monotonic()
        if self.halt:
            return
        if start - self._start > config.RUN_SECONDS:
            self.say(f"{q.url} left for the next run")
            return
        try:
            left, used = self.money()
            tier = config.FULL if trial else budget.choose_tier(self.clock(), left, used, practice)
            if tier is None:
                self.say(f"{q.url} skipped: the budget does not allow it")
                if not practice:
                    self.alert("the AI budget is used up; season questions are being missed")
                return
            extra = {} if self.reader is None else {"reader": self.reader}
            # The half-price queue is asked only if, should it be too slow, there is still time for the full price and
            # for a Metaculus that is down when the forecast is ready.
            queue = tier.forecasters[0].half_price is not None \
                and q.seconds_left(self.clock()) >= config.QUESTION_SECONDS + config.POST_SECONDS
            with self._lock:
                slow = queue and not self.state.try_queue()
            self.say(f"{q.url} started | {tier.name}" + (" | not in the queue, too slow lately" if slow else ""))
            result = pipeline.work(q, self.llm, tier, queue and not slow, clock=self.clock, **extra)
            with self._lock:
                self.state.queue_did(result.queue)
            try:
                if not self.submit(q, result, trial):
                    self.say(f"{q.url} already forecast by another run")
                    self.alert("the same questions are paid for twice: the bot seems to run in two places")
                    return
            except (MetaculusError, ModelError) as error:
                error.cost = result.cost
                raise
        except (OutOfMoney, Setup):
            self.halt = True
            raise
        except Exception as error:
            self.lost(q, error, trial)
            return
        with self._lock:
            self.posted += 1
            self.planned += tier.expected_cost
            self.state.tries.pop(str(q.post_id), None)
            self.state.weak = self.state.weak + 1 if result.weak else 0
            self.state.bare = self.state.bare + 1 if result.bare else 0
            number, paid, planned = self.state.bill
            bill = [number + 1, paid + result.cost, planned + tier.expected_cost]
            due = bill[0] >= config.PRICE_QUESTIONS
            self.state.bill = [0, 0.0, 0.0] if due else bill
            self.state.total[0] += 1
            self.state.total[3] = int(self.clock().timestamp())
        self.say(f"{q.url} posted | {q.kind} | {tier.name} | {len(result.models)}/{result.asked} models: "
                 f"{', '.join(result.models)} | {result.searches} searches | ${result.cost:.3f} | "
                 f"{time.monotonic() - start:.0f} s")
        for problem in result.problems:
            self.say(f"   note: {problem}")
        if self.state.weak >= config.WEAK_QUESTIONS:
            self.alert("the main AI model has not answered for several questions in a row")
        if self.state.bare >= config.BARE_QUESTIONS:
            self.alert("web search has not worked for several questions in a row")
        if due and bill[1] > config.PRICE_LIMIT * bill[2]:
            self.alert(f"the AI models cost more than planned: ${bill[1]:.2f} for {bill[0]} questions "
                       f"instead of ${bill[2]:.2f}")

    def lost(self, q: Question, error: Exception, trial: bool) -> None:
        """No forecast for this question: remember what was paid, so as not to pay for ever."""
        refused = isinstance(error, MetaculusError) and not error.passing
        if isinstance(error, (ModelError, answers.BadAnswer)) or refused:
            self.failed += 1
            self.say(f"{q.url} failed: {hide(error)}")
        else:
            self.trouble(error, q.url)
        if refused and error.status in (401, 403):
            self.halt = True
        if refused and error.status != 405:    # 405: the question closed in the meantime
            self.alert(f"Metaculus refused a forecast (error {error.status or 'unknown answer'})")
        # A failure that cost nothing is not counted.
        paid = getattr(error, "cost", 1.0) > 0.01
        if paid or refused:
            with self._lock:
                key = str(q.post_id)
                more = config.PAID_TRIES if refused and error.status == 400 else 1
                self.state.tries[key] = self.state.tries.get(key, 0) + more
                given_up = self.state.tries[key] >= config.PAID_TRIES
            if given_up and not trial and not refused:     # a refusal has its own alert, just above
                self.alert(f"a question is given up after {config.PAID_TRIES} paid failures: {q.url}")
        if not trial and q.seconds_left(self.clock()) < 45 * 60:
            self.alert(f"a question is about to close without a forecast: {q.url}")

    def submit(self, q: Question, result: pipeline.Result, trial: bool) -> bool:
        """Look, then post forecast and comment together. Insist if Metaculus is down: waiting is free.

        False when another run has already forecast this question.
        """
        payload = answers.payload(q, result.forecast)
        now = time.monotonic()
        until = min(now + config.POST_SECONDS, now + q.seconds_left(self.clock()) - 45,
                    self._start + config.JOB_SECONDS)
        wait, sent = self.metaculus.pause, False
        while True:
            try:
                try:
                    current = self.metaculus.question(q.post_id)
                except MetaculusError as error:
                    if sent or not error.passing:
                        raise
                    current = None         # not readable just now: try to post all the same
                if current is not None and not trial:
                    if current.already_forecast:
                        return sent        # our own attempt, whose reply was lost, or another run's
                    if current.seconds_left(self.clock()) <= 0:
                        raise ModelError("closed before the forecast was ready")
                sent = True
                self.metaculus.submit(q, payload, result.comment, result.short_comment)
                return True
            except MetaculusError as error:
                slow = 15 * self.metaculus.pause
                if sent and until - time.monotonic() > 3 * slow:
                    wait = max(wait, slow)     # the server may still be saving: do not send twice
                if not error.passing or time.monotonic() + wait >= until:
                    raise
            time.sleep(wait)
            wait = min(60.0, wait * 2)

    # ------------------------------------------------------------ modes
    def check(self) -> None:
        self.account()
        left, used = self.money()
        self.say("Metaculus token: accepted")
        self.say(f"OpenRouter key: accepted, ${left:.2f} left, ${used:.2f} used")
        for name, slug, start in (("Testing area", config.TEST_AREA, None),
                                  ("Practice round", config.PRACTICE.slug, config.PRACTICE.first_day),
                                  ("Season", config.SEASON.slug, config.SEASON.first_day)):
            try:
                posts = self.metaculus.posts([slug], "open")
            except MetaculusError as error:
                if start is None or self.clock() >= start or error.passing:
                    raise
                self.say(f"{name} ({slug}): not visible yet, it starts on {start:%d %B}")
                continue
            questions = [q for q in map(parse_post, posts) if q]
            self.say(f"{name} ({slug}): {len(questions)} open question(s) readable")
            if start:                      # questions of the testing area are not scored
                self.timing(slug, questions)

    def timing(self, slug: str, questions: list[Question]) -> None:
        """How long questions count after they open. The pause between two runs must be much shorter."""
        for q in questions[:3]:
            if q.opened and q.deadline and q.closes:
                self.say(f"   opened {q.opened:%d %b %Y %H:%M}, counts until {q.deadline:%d %b %Y %H:%M}, "
                         f"closes {q.closes:%d %b %Y %H:%M} UTC")
        past = [q for status in ("closed", "resolved")
                for q in map(parse_post, self.metaculus.posts([slug], status, most=100))
                if q and q.opened and q.deadline and q.closes]
        spans = Counter((round((q.deadline - q.opened).total_seconds() / 60),
                         round((q.closes - q.opened).total_seconds() / 60)) for q in past)
        for (counted, until), number in spans.most_common(5):
            self.say(f"   {number} past question(s) counted for {counted} minutes, open for {until}")

    def price(self) -> None:
        """The main model searches once, in its half-price queue. The bill and the amount of text tell the price."""
        if self.money()[0] < config.STOP_BELOW_USD:
            raise Setup("not enough money left on the OpenRouter key")
        member = config.FULL.forecasters[0]
        reply = self.llm.ask(
            member.model, "Who received the latest Nobel Peace Prize? Search the web once, then answer in one sentence.",
            max_tokens=4000, effort="low", tools=[search_tool(member.engine, 1)], provider=member.half_price,
            stop_tools_when=[{"type": "step_count_is", "step_count": 3}],
            seconds=config.QUEUE_SECONDS, silence=config.QUEUE_SECONDS, buys=1)
        self.say(f"{member.model}: ${reply.cost:.4f} for {json.dumps(reply.usage)}")

    def test(self) -> None:
        self.account()
        if self.money()[0] < config.TRIAL_NEEDS_USD:
            raise Setup(f"the test needs at least ${config.TRIAL_NEEDS_USD:.2f} left on the OpenRouter key")
        found: dict[str, Question] = {}
        for post in self.metaculus.posts([config.TEST_AREA], "open"):
            q = parse_post(post)
            if q is None:
                continue
            q.deadline = q.closes          # scoring times mean nothing for unscored questions
            if q.seconds_left(self.clock()) > 2 * config.HURRY_SECONDS:
                found.setdefault(q.kind, q)
        self.each(list(found.values()), lambda q: self.handle(q, False, trial=True))
        for kind in TYPES:
            if kind not in found:
                self.failed += 1
                self.say(f"no open {kind.replace('_', ' ')} question in the testing area: not tested")

    def run(self) -> None:
        now = self.clock()
        early = {config.SEASON: timedelta(days=1)}     # its page may open a little before its first day
        active = [t for t in (config.SEASON, config.PRACTICE)
                  if t.first_day - early.get(t, timedelta(0)) <= now < t.last_day]
        if not active:
            self.say("No tournament at this date: nothing to do.")
            return
        self.account()
        left, used = self.money()
        if timedelta(days=-3) <= now - config.SEASON.first_day < timedelta(days=7) \
                and left < budget.questions_to_come(now) * config.MINIMAL.expected_cost:
            self.alert("the OpenRouter key cannot pay for the whole season: buy credits, then raise its limit")
        for tournament in active:          # the season is counted apart from the practice round
            if self.state.total[2] < tournament.first_day.timestamp() <= now.timestamp():
                self.state.total = [0, 0, int(now.timestamp()), 0]
        for tournament in active:
            try:
                self.tournament(tournament, now)
            except (Setup, OutOfMoney, BadKey):
                raise
            except Exception as error:     # one tournament must not stop the other
                self.trouble(error, tournament.slug)
        if self.posted or self.failed:
            left, after = self.money()
            self.say(f"Money: ${after - used:.3f} spent by this run for ${self.planned:.3f} expected, "
                     f"${left:.2f} left")
        # Whatever the reason, known or not, a season without forecasts must be told. (In the second week of a
        # practice round, it is normal.)
        quiet = int(now.timestamp() - max(self.state.total[2:])) // 86400
        if now >= config.SEASON.first_day and quiet > 0 and quiet % config.QUIET_DAYS == 0:
            self.alert(f"no forecast for {quiet} days: has the tournament no open question, or another name?")

    def tournament(self, tournament: config.Tournament, now: datetime) -> None:
        practice = tournament is config.PRACTICE
        todo = []
        for post in self.metaculus.posts([tournament.slug], "open"):
            q = parse_post(post)
            if q is None:
                if supported(post):
                    self.failed += 1
                    self.alert(f"a question cannot be read: post {int(post['id'])}")
                continue
            if q.already_forecast or q.seconds_left(now) < config.MIN_SECONDS_LEFT:
                continue
            if self.state.tries.get(str(q.post_id), 0) >= config.PAID_TRIES:
                self.say(f"{q.url} skipped: it already failed {config.PAID_TRIES} times")
                continue
            todo.append(q)
        todo.sort(key=lambda q: q.seconds_left(now))
        self.say(f"{tournament.slug}: {len(todo)} question(s) to forecast")
        if practice:                       # near the end of its money, start only what it can pay
            left = budget.practice_money(*self.money())
            if left <= config.PRACTICE_CAP_USD / 2:
                todo = todo[:int(max(0.0, left) / config.MINIMAL.expected_cost)]
        try:
            self.each(todo, lambda q: self.handle(q, practice))
        finally:
            self.missed(tournament, now)

    def missed(self, tournament: config.Tournament, now: datetime) -> None:
        """Count each question that closed without a forecast since the count began, and warn once."""
        planned = False
        if tournament is config.PRACTICE:  # once its money is used up, as planned: count, but do not warn
            planned = budget.choose_tier(now, *self.money(), True) is None
        counted = max(timedelta(days=1), now - datetime.fromtimestamp(self.state.total[2], timezone.utc))
        lost = {}                          # by number: a question may close between two lists
        for status in ("open", "closed", "resolved"):   # scoring can end before the question closes
            for q in map(parse_post, self.metaculus.posts([tournament.slug], status, most=100)):
                if (q and q.deadline and timedelta(0) <= now - q.deadline < counted
                        and q.opened and q.opened >= tournament.first_day
                        and not q.already_forecast and q.post_id not in self.state.told):
                    lost[q.post_id] = q.url
        self.state.total[1] += len(lost)
        self.state.told += lost
        for url in lost.values():
            self.say(f"{url} closed without a forecast")
        if lost and not planned:
            self.alert("closed without a forecast: " + ", ".join(list(lost.values())[:10]))

    def each(self, questions: list[Question], handle) -> None:
        errors = []
        with ThreadPoolExecutor(config.QUESTIONS_AT_ONCE) as pool:
            for job in [pool.submit(handle, q) for q in questions]:
                try:
                    job.result()
                except Exception as error:  # let the other questions finish first
                    errors.append(error)
        if errors:
            raise errors[0]

    def finish(self) -> None:
        """After a run: outages that last, then the files for the workflow."""
        self.state.down = self.state.down + 1 if self.outage and not self.posted else 0
        if self.state.down >= config.OUTAGE_RUNS:
            self.alert("Metaculus or OpenRouter has not answered properly for several runs in a row")
        self.say(f"Done: {self.posted} posted, {self.failed} failed.")
        if self.state.total[2]:            # nothing to count before the first tournament
            self.say(self.state.so_far())
        with open(STATE_FILE, "w", encoding="utf-8") as file:
            file.write(self.state.text())
        if self.alerts:
            with open(ALERT_FILE, "w", encoding="utf-8") as file:
                file.write("\n".join(f"- {a}" for a in self.alerts) + "\n")


def hide(error: Exception) -> str:
    """The message of an error without any figure of the forecast that Metaculus may quote back."""
    text = str(error)
    if isinstance(error, MetaculusError) and error.status is not None:
        return f"{error.status} " + re.sub(r"\d", "#", text.removeprefix(str(error.status)).strip())
    return text


def main(argv: list[str], bot: Bot | None = None) -> int:
    mode = argv[1] if len(argv) == 2 else ""
    if mode not in ("check", "price", "test", "run"):
        print(__doc__)
        return 2
    keys = {name: os.environ.get(name, "").strip() for name in ("METACULUS_TOKEN", "OPENROUTER_API_KEY")}
    absent = [name for name, value in keys.items() if not value] if bot is None else []
    bot = bot or Bot(Metaculus(keys["METACULUS_TOKEN"]),
                     OpenRouter(keys["OPENROUTER_API_KEY"], silence=config.SILENCE_SECONDS),
                     state=State(os.environ.get("BOT_STATE", "")))
    code = 0
    try:
        if absent:
            raise Setup(f"missing secret: {', '.join(absent)}")
        getattr(bot, mode)()
    except Setup as error:
        bot.say(f"SETUP PROBLEM: {error}")
        bot.alert(f"setup problem: {error}")
        code = 1
    except Exception as error:
        bot.trouble(error, "the run")
    if mode == "run":
        bot.finish()
    else:
        for text in bot.alerts:
            bot.say(f"PROBLEM: {text}")
    sys.stdout.flush()
    return 1 if code or bot.failed or (bot.alerts and mode != "run") else 0


if __name__ == "__main__":
    status = main(sys.argv)
    os._exit(status)                       # a stalled network thread must not keep the run alive
