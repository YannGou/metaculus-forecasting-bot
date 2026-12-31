"""The whole bot against the stand-in servers."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import bot as program
from forecaster import config, llm
from forecaster.llm import OpenRouter
from forecaster.metaculus import Metaculus

from .fake import Servers, World, default_answer, question

POST = "/questions/bulk-forecast-comment/"
NOON = datetime(2027, 2, 1, 11, 0, tzinfo=timezone.utc)
SEASON, PRACTICE = config.SEASON.slug, config.PRACTICE.slug
ALL = [question(1), question(2, "multiple_choice"), question(3, "numeric"), question(4, "discrete")]


def no_web(url, *_):
    raise OSError("no web in tests")


class Case(unittest.TestCase):
    def start(self, posts=None, now=NOON, token="good-token", key="good-key", **world):
        posts = posts if posts is not None else {SEASON: json.loads(json.dumps(ALL))}
        for slug in (SEASON, PRACTICE, config.TEST_AREA):
            posts.setdefault(slug, [])      # the three exist on the server
        self.world = World(posts)
        for name, value in world.items():
            setattr(self.world, name, value)
        self.servers = Servers(self.world)
        self.addCleanup(self.servers.close)
        self.bot = program.Bot(Metaculus(token, self.servers.metaculus, spacing=0, pause=0.002),
                               OpenRouter(key, self.servers.openrouter, pause=0.01),
                               clock=lambda: now, reader=no_web)
        self.out = io.StringIO()

    def go(self, mode="run"):
        """The mode alone: a problem that stops it is raised."""
        with contextlib.redirect_stdout(self.out):
            getattr(self.bot, mode)()
        return self.out.getvalue()

    def whole(self, mode="run"):
        """The program as the workflow starts it: (exit code, log, alert file, state file)."""
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                with contextlib.redirect_stdout(self.out):
                    code = program.main(["bot.py", mode], self.bot)
                files = [Path(f).read_text() if os.path.exists(f) else "" for f in ("alert.txt", "state.json")]
            finally:
                os.chdir(here)
        return code, self.out.getvalue(), *files

    def again(self):
        """The next run: a new program that knows only what the last one wrote."""
        return program.Bot(self.bot.metaculus, self.bot.llm, clock=self.bot.clock, reader=no_web,
                           state=program.State(self.bot.state.text()))

    def posted(self):
        return sorted(p for p, _ in self.world.forecasts)


class Normal(Case):
    def test_every_type_is_forecast_once_with_a_private_comment(self):
        self.start()
        log = self.go()
        self.assertEqual(self.posted(), [9001, 9002, 9003, 9004], log)
        self.assertEqual(sorted(c["on_post"] for c in self.world.comments), [9001, 9002, 9003, 9004])
        self.assertTrue(all(c["is_private"] and c["included_forecast"] for c in self.world.comments))
        self.assertTrue(all(c["text"].startswith("**Forecast: ") for c in self.world.comments))
        self.assertEqual((self.bot.posted, self.bot.failed, self.bot.alerts), (4, 0, []))

    def test_a_second_run_does_nothing_and_costs_nothing(self):
        self.start()
        self.go()
        calls = len(self.world.calls)
        self.go()
        self.assertEqual(len(self.world.forecasts), 4)
        self.assertEqual(len(self.world.calls), calls)

    def test_the_log_is_public_and_shows_no_forecast(self):
        self.start({SEASON: [question(1)]})
        log = self.go()
        for secret in ("30%", "30.0%", "0.3", "good-key", "good-token", "Reasoning", "Fact one"):
            self.assertNotIn(secret, log.replace("$0.0", ""))

    def test_forecast_values(self):
        self.start()
        self.go()
        sent = {p: f for p, f in self.world.forecasts}
        self.assertAlmostEqual(sent[9001]["probability_yes"], 0.30)
        self.assertAlmostEqual(sent[9002]["probability_yes_per_category"]["Red"], 0.70, delta=0.02)
        cdf = sent[9003]["continuous_cdf"]
        self.assertAlmostEqual(cdf[70], 0.5, delta=0.01)        # 35 on a 0-100 range of 200 steps
        discrete = sent[9004]["continuous_cdf"]
        self.assertAlmostEqual(discrete[4] - discrete[3], 0.40, delta=0.02)   # the value 3
        self.assertAlmostEqual(1 - discrete[-1], 0.05, delta=0.01)

    def test_weights(self):
        def answer(body):
            text = default_answer(body)
            strong = "helium" in body["model"]
            return text.replace('"probability_percent": 30', f'"probability_percent": {50 if strong else 20}')
        self.start({SEASON: [question(1)]}, answer=answer)
        self.go()
        self.assertAlmostEqual(self.world.forecasts[0][1]["probability_yes"], 0.40)

    def test_already_forecast_questions_are_left_alone(self):
        self.start({SEASON: [question(1, my_forecasts={"latest": {"forecast_values": [0.4, 0.6]}})]})
        self.go()
        self.assertEqual((self.world.forecasts, self.world.calls), ([], []))

    def test_groups_dates_and_notebooks_are_ignored(self):
        self.start({SEASON: [{"id": 1, "group_of_questions": {"questions": []}}, {"id": 2, "notebook": {}},
                             question(3, "date"), question(1)]})
        self.go()
        self.assertEqual(self.posted(), [9001])

    def test_more_than_one_page_of_questions(self):
        self.start({SEASON: [question(i) for i in range(1, 104)]}, cost=0.0)
        self.assertEqual(len(self.bot.metaculus.posts([SEASON], "open")), 103)

    def test_most_urgent_first(self):
        late = question(1)
        soon = question(2, scheduled_close_time="2027-02-01T11:40:00Z")
        self.start({SEASON: [late, soon]})
        config_before = config.QUESTIONS_AT_ONCE
        config.QUESTIONS_AT_ONCE = 1
        try:
            self.go()
        finally:
            config.QUESTIONS_AT_ONCE = config_before
        self.assertEqual([p for p, _ in self.world.forecasts], [9002, 9001])


class Tournaments(Case):
    def both(self, now):
        self.start({SEASON: [question(1, scheduled_close_time=None, spot_scoring_time=None)],
                    PRACTICE: [question(2, scheduled_close_time=None, spot_scoring_time=None)]}, now=now)
        self.go()
        return self.posted()

    def test_calendar(self):
        self.assertEqual(self.both(datetime(2027, 1, 10, 12, tzinfo=timezone.utc)), [])
        self.assertEqual(self.both(datetime(2027, 1, 12, tzinfo=timezone.utc)), [9002])
        self.assertEqual(self.both(datetime(2027, 1, 24, 12, tzinfo=timezone.utc)), [9001, 9002])
        self.assertEqual(self.both(datetime(2027, 1, 25, 1, tzinfo=timezone.utc)), [9001])
        self.assertEqual(self.both(datetime(2027, 5, 4, tzinfo=timezone.utc)), [])


class Money(Case):
    def refuse(self, words, **key):
        self.start()
        self.world.key.update(key)
        with self.assertRaisesRegex(program.Setup, words):
            self.go()
        self.assertEqual((self.world.calls, self.world.forecasts), ([], []))

    def test_key_without_limit(self):
        self.refuse("no spending limit", limit=None, limit_remaining=None)

    def test_key_with_a_limit_that_resets(self):
        self.refuse("resets", limit_reset="monthly")

    def test_key_with_too_high_a_limit(self):
        self.refuse("more than", limit=500, limit_remaining=500)

    def test_wrong_key(self):
        self.start(key="bad-key")
        with self.assertRaisesRegex(program.Setup, "OPENROUTER_API_KEY"):
            self.go()

    def test_empty_key_alerts(self):
        self.start()
        self.world.key.update(limit_remaining=0.01, usage=49.99)
        self.go()
        self.assertEqual(self.world.calls, [])
        self.assertIn("budget", self.bot.alerts[0])

    def test_credit_runs_out_in_the_middle(self):
        self.start({SEASON: [question(1)]})
        self.world.trouble = lambda s, m, path, b, n: (
            (402, {"error": {"code": 402, "message": "Insufficient credits"}}) if "chat" in path else None)
        self.whole()
        self.assertEqual(self.world.forecasts, [])
        self.assertIn("refuses to pay", self.bot.alerts[0])
        self.assertEqual(self.world.count["or POST /chat/completions"], 1)       # stops at once

    def test_credit_runs_out_during_the_forecasts(self):
        self.start({SEASON: [question(1)]})
        self.world.trouble = lambda s, m, path, b, n: (
            (403, {"error": {"code": 403, "message": "Key limit exceeded",
                             "metadata": {"limit_source": "openrouter_key_limit"}}})
            if "chat" in path and b.get("tools") else None)
        self.whole()
        self.assertEqual(self.world.forecasts, [])
        self.assertIn("refuses to pay", self.bot.alerts[0])
        self.assertEqual(len(self.world.calls), 1)               # only the keywords were paid

    def test_too_many_requests_in_flight_is_not_an_empty_purse(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and count <= 2:
                return 402, {"error": {"code": 402, "message": "in flight", "metadata": {
                    "limit_source": "openrouter_in_flight_budget"}}}, headers
        for headers in ({"Retry-After": "0.05"}, {}):
            self.start({SEASON: [question(1)]}, trouble=trouble)
            self.go()
            self.assertEqual((len(self.world.forecasts), self.bot.alerts), (1, []))

    def test_the_tier_follows_the_money(self):
        # the same tiers at the start of the season and near its end
        far = dict(scheduled_close_time=None, spot_scoring_time=None)
        for month, left, tier, models in ((2, 34.0, "economy", "2/2"), (2, 15.0, "minimal", "2/2"),
                                          (3, 40.0, "full", "3/3"), (4, 4.0, "minimal", "2/2")):
            self.start({SEASON: [question(1, **far)]}, now=datetime(2027, month, 15, 11, tzinfo=timezone.utc))
            self.world.key.update(limit_remaining=left, usage=50 - left)
            self.assertIn(f"| {tier} | {models} models", self.go())

    def test_ceiling_of_one_question(self):
        self.start({SEASON: [question(1)]}, cost=0.46)
        self.go()
        # once 45 cents are gone: no research, but one plain call still saves the question
        self.assertEqual([bool(c.get("tools")) for c in self.world.calls], [False, False])
        self.assertEqual(len(self.world.forecasts), 1)

    def test_failed_calls_count_too(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and body.get("tools"):
                return 200, {"model": body["model"], "usage": {"cost": 0.12}, "choices": [
                    {"finish_reason": "length", "message": {"content": ""}}]}
        self.start({SEASON: [question(1)]}, trouble=trouble)
        log = self.go()
        # keywords, the main model in the queue and at full price, the other member, the last resort
        self.assertEqual(self.world.count["or POST /chat/completions"], 5)
        self.assertIn("$0.380", log)
        self.assertEqual(len(self.world.forecasts), 1)

    def test_the_last_practice_money_is_used_without_a_false_alert(self):
        january = datetime(2027, 1, 20, 11, tzinfo=timezone.utc)
        start = (january - timedelta(hours=1)).isoformat()
        dates = dict(open_time=start, scheduled_close_time=(january + timedelta(hours=2)).isoformat(),
                     spot_scoring_time=None)
        self.start({PRACTICE: [question(i, **dates) for i in range(1, 6)]}, now=january, cost=0.02)
        self.world.key.update(limit_remaining=44.25, usage=5.75)
        self.go()
        self.assertEqual(len(self.world.forecasts), 4)         # four times 5.5 cents, not five
        left = next(p for p in self.world.posts[PRACTICE] if p["id"] not in self.posted())
        left["question"]["status"] = "closed"
        self.bot = self.again()
        self.bot.clock = lambda: january + timedelta(hours=3)
        self.go()
        self.assertEqual((self.bot.alerts, self.bot.state.total[:2]), ([], [4, 1]))     # counted, but as planned

    def test_reminds_the_owner_to_pay_for_the_season(self):
        for month, day, left, told in ((1, 21, 9.0, 0), (1, 22, 9.0, 1), (1, 25, 15.0, 1), (1, 31, 15.0, 1),
                                       (1, 25, 44.0, 0), (2, 1, 9.0, 0)):
            self.start({}, now=datetime(2027, month, day, 11, tzinfo=timezone.utc))
            self.world.key.update(limit_remaining=left, usage=1.0)
            self.go()
            self.assertEqual(["cannot pay for the whole season" in a for a in self.bot.alerts], [True] * told,
                             (month, day, left))

    def test_an_answer_cut_by_the_network_is_paid_and_counted(self):
        """The price arrives with the end of the answer: without it, count a likely amount."""
        def cut():
            yield b": OPENROUTER PROCESSING\n\n"
            raise ConnectionResetError

        def trouble(service, method, path, body, count):
            if "chat" in path and '"queries"' not in body["messages"][0]["content"]:
                bought.append((body["model"], bool(body.get("tools"))))
                if body.get("tools") and "helium" in body["model"]:
                    queued.append("flex" in str(body.get("provider")))
                return 200, cut
        bought: list = []
        queued: list[bool] = []
        self.start({SEASON: [question(1)]}, trouble=trouble)
        log = self.go()
        self.assertEqual(queued, [True, False])                                # once more, at full price
        self.assertEqual(sum(tools for _, tools in bought), 4)                 # and no substitute
        self.assertIn("Money:", log)
        for _ in range(3):
            self.bot = self.again()
            self.go()
        self.assertEqual(sum(tools for _, tools in bought), 8)                 # two runs, not four
        self.assertEqual(self.bot.state.tries, {"9001": 2})

    def test_giving_up_a_question_raises_an_alert(self):
        self.start({SEASON: [question(1)]}, answer=lambda b: "nothing useful")
        self.go()
        self.assertEqual(self.bot.alerts, [])
        self.bot = self.again()
        self.go()
        self.assertIn("given up", self.bot.alerts[0])

    def test_a_hang_that_costs_nothing_does_not_condemn_the_question(self):
        def trouble(service, method, path, body, count):
            if "chat" in path:
                time.sleep(0.5)
        self.start({SEASON: [question(1)]}, trouble=trouble)
        before = config.MODEL_CALL_SECONDS, config.QUEUE_SECONDS
        config.MODEL_CALL_SECONDS = config.QUEUE_SECONDS = 1.0
        self.bot.llm._silence = 0.2
        try:
            for _ in range(3):
                self.go()
                self.assertEqual(self.bot.state.tries, {})
                self.bot = self.again()
        finally:
            config.MODEL_CALL_SECONDS, config.QUEUE_SECONDS = before

    def test_prices_above_the_plan_raise_an_alert(self):
        # three calls per question in the tier "economy", planned at $0.125: 1.25 and 1.15 times the plan
        for cost, told in ((0.052, ["$1.56 for 10 questions instead of $1.25"]), (0.048, [])):
            self.start({SEASON: [question(i) for i in range(1, 11)]}, cost=cost)
            later = self.world.posts[SEASON][6:]
            del self.world.posts[SEASON][6:]
            self.go()
            self.assertEqual((self.bot.alerts, self.bot.state.bill[0]), ([], 6))
            self.world.posts[SEASON] += later
            self.bot = self.again()                            # the count goes on from run to run
            self.go()
            self.assertEqual([a.split("planned: ")[1] for a in self.bot.alerts], told)
            self.assertEqual(self.bot.state.bill[0], 0)

    def test_practice_has_its_own_ceiling(self):
        january = datetime(2027, 1, 24, 11, tzinfo=timezone.utc)
        free = dict(scheduled_close_time=None, spot_scoring_time=None)
        self.start({SEASON: [question(1, **free)], PRACTICE: [question(2, **free)]}, now=january)
        self.world.key.update(limit_remaining=43.99, usage=6.01)
        self.go()
        self.assertEqual(self.posted(), [9001])
        self.assertEqual(self.bot.alerts, [])


class Trouble(Case):
    def one(self, trouble=None, now=NOON, kind="binary", **world):
        self.start({SEASON: [question(1, kind)]}, now=now, **world)
        if trouble:
            self.world.trouble = trouble
        return self.go()

    def test_passing_errors_are_retried(self):
        def trouble(service, method, path, body, count):
            if count == 1:
                return 503, {"error": {"code": 503, "message": "busy"}}
        self.one(trouble)
        self.assertEqual((len(self.world.forecasts), len(self.world.comments)), (1, 1))

    def test_error_inside_a_200_reply(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "helium" in body["model"]:
                return 200, {"error": {"code": 502, "message": "provider failed"}}
        log = self.one(trouble)
        self.assertEqual(len(self.world.forecasts), 1)
        self.assertIn("2/2 models: gemini-4-hydrogen", log)
        self.assertIn("note: gemini-helium: 502", log)         # a substitution leaves a trace

    def helium(self):
        return [c for c in self.world.calls if "helium" in c["model"]]

    def test_the_half_price_host_is_named_first_and_the_others_stay_allowed(self):
        log = self.one()
        (call,) = self.helium()
        # "only" or "allow_fallbacks" would lose a paid research as soon as the cheap queue is full
        self.assertEqual(call["provider"], {"order": ["google-ai-studio/flex"]})
        self.assertIn("2/2 models: gemini-helium (half price first) $0.010, kimi-k3.2-flash $0.010 |", log)

    def test_half_price_service_first_then_the_normal_one(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "flex" in str(body.get("provider")):
                return 429, {"error": {"code": 429, "message": "no capacity"}}
        self.one(trouble)
        self.assertEqual([c.get("provider") for c in self.helium()], [None])
        self.assertIn("note: gemini-helium (half price first): 429", self.out.getvalue())
        self.assertAlmostEqual(self.world.forecasts[0][1]["probability_yes"], 0.30)

    def test_whatever_fails_in_the_queue_the_main_model_is_bought_at_full_price(self):
        cut = {"cut": True, "choices": [{"finish_reason": None, "message": {"content": "The ev"}}]}
        lost = {"choices": [], "error": {"code": 502, "message": "lost"}}
        empty = {"choices": [{"finish_reason": "length", "message": {"content": ""}}], "usage": {"cost": 0.09}}
        for reply in (cut, lost, empty):
            def trouble(service, method, path, body, count, reply=reply):
                if "chat" in path and "flex" in str(body.get("provider")):
                    queued.append(1)
                    return 200, reply
            queued: list[int] = []
            log = self.one(trouble)
            self.assertEqual((len(queued), [c.get("provider") for c in self.helium()]), (1, [None]), reply)
            self.assertIn("2/2 models: gemini-helium $0.010,", log)

    def test_a_queue_that_cost_nothing_leaves_two_purchases_at_full_price(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "helium" in body["model"]:
                if "flex" in str(body.get("provider")):
                    return 429, {"error": {"code": 429, "message": "no capacity"}}
                if not cut:
                    cut.append(1)
                    return 200, {"cut": True, "choices": [{"finish_reason": None, "message": {"content": "The"}}]}
        cut: list[int] = []
        log = self.one(trouble)
        self.assertRegex(log, r"2/2 models: gemini-helium \$0\.010,.* \$0\.120 ")        # the lost one is counted
        self.assertIn("note: gemini-helium: a first answer was cut (about $0.09 lost)", log)
        self.assertEqual((len(cut), len(self.helium())), (1, 1))

    def test_a_free_refusal_at_full_price_does_not_replace_the_main_model(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "helium" in body["model"]:
                asked.append("flex" in str(body.get("provider")))
                if len(asked) == 1:                            # bought in the queue, and lost
                    return 200, {"cut": True, "choices": [{"finish_reason": None, "message": {"content": "The"}}]}
                if len(asked) == 2:
                    return 503, {"error": {"code": 503, "message": "busy"}}
        asked: list[bool] = []
        self.assertIn("2/2 models: gemini-helium $0.010,", self.one(trouble))
        self.assertEqual(asked, [True, False, False])

    def test_an_error_counts_as_a_purchase_only_if_it_comes_late(self):
        def error():
            yield b": OPENROUTER PROCESSING\n\n"
            time.sleep(0.4)
            yield b'data: {"choices": [], "error": {"code": 502, "message": "lost"}}\n\n'

        def trouble(service, method, path, body, count):
            if "chat" in path and "helium" in body["model"]:
                asked.append("flex" in str(body.get("provider")))
                return 200, error
        # early: nothing is bought yet, the main model gets its two chances and then its substitute;
        # late: bought twice, at a price that never came (9 cents each are counted), and no substitute
        for early, times, end in ((20, [True, False, False], r"2/2 models: gemini-4-hydrogen .* \$0\.030"),
                                  (0.2, [True, False], r"1/2 models: kimi.* \$0\.200(.|\n)*"
                                   r"price first\): 502 lost \(about \$0\.09 lost\)")):
            asked: list[bool] = []
            with mock.patch.object(llm, "EARLY_SECONDS", early):
                log = self.one(trouble)
            self.assertEqual(asked, times)
            self.assertRegex(log, end)

    def test_an_unreadable_answer_from_the_queue_is_bought_once_more(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "helium" in body["model"]:
                asked.append("flex" in str(body.get("provider")))
                if cut and not asked[-1]:
                    return 200, {"cut": True, "choices": [{"finish_reason": None, "message": {"content": "The"}}]}

        def answer(body):
            repair = "luna" in body["model"] and '"queries"' not in body["messages"][0]["content"]
            lost = unreadable in str(body.get("provider")) + body["model"]
            return "I cannot decide." if repair or lost else default_answer(body)
        for unreadable, cut, end in (("flex", False, "2/2 models: gemini-helium $0.010,"),
                                     ("helium", False, "1/2 models: kimi"), ("flex", True, "1/2 models: kimi")):
            asked: list[bool] = []
            log = self.one(trouble, answer=answer)
            self.assertIn(end, log)
            self.assertIn("note: gemini-helium (half price first): no JSON block", log)
            self.assertEqual(asked, [True, False])             # never a third time

    def test_the_queue_may_stay_silent_longer_than_another_call(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "flex" in str(body.get("provider")):
                time.sleep(1.6)
        self.start({SEASON: [question(1)]}, trouble=trouble)
        self.bot.llm._silence = 1.0
        self.assertIn("2/2 models: gemini-helium (half price first)", self.go())

    def test_the_slow_queue_is_used_only_if_everything_after_it_has_its_time(self):
        # the queue, then the full price, then a Metaculus that is down: 65 minutes
        for minutes_left, queued in ((66, True), (64, False), (30, False)):
            self.one(now=NOON + timedelta(minutes=120 - minutes_left))
            (call,) = self.helium()
            self.assertTrue(call["tools"])                     # there is time for research in all cases
            self.assertEqual("flex" in str(call.get("provider")), queued, minutes_left)

    def test_a_queue_that_stays_too_slow_is_left_and_tried_again_for_one_question_in_ten(self):
        def waiting():
            for _ in range(20):
                yield b": OPENROUTER PROCESSING\n\n"
                time.sleep(0.2)

        def trouble(service, method, path, body, count):
            if "chat" in path and "flex" in str(body.get("provider")):
                queued.append(1)
                if slow:
                    return 200, waiting

        def go(first, last, **key):
            self.world.posts[SEASON] = [question(i) for i in range(first, last + 1)]
            self.world.key.update(key)
            self.out.truncate(0)
            self.bot = self.again()                            # what a run learns must reach the next one
            log = self.go()
            self.assertEqual(log.count(" posted | "), last + 1 - first, log)
            before, queued[:] = len(queued), []
            return before, log.count("not in the queue, too slow lately"), self.bot.state.slow
        queued: list[int] = []
        slow = True
        self.start(trouble=trouble)
        self.limits(QUEUE_SECONDS=3.0)
        self.assertEqual(go(1, 5), (5, 0, 3))                  # five at the same time: all lost
        self.assertEqual(go(6, 11), (0, 6, 9))                 # at full price at once
        self.assertEqual(go(12, 12), (1, 0, 10))               # one to see: still too slow
        self.assertEqual(go(13, 13, limit_remaining=15.0), (0, 0, 10))     # a cheap question says nothing...
        self.bot.clock = lambda: NOON + timedelta(minutes=56)
        self.assertEqual(go(13, 13, limit_remaining=42.0), (0, 0, 10))     # ... nor does a late one
        self.bot.clock = lambda: NOON
        self.assertEqual(go(14, 22), (0, 9, 19))
        slow = False
        self.limits(QUEUE_SECONDS=60.0)
        self.assertEqual(go(23, 23), (1, 0, 0))                # it answers again
        self.assertEqual(go(24, 25), (2, 0, 0))

    def test_the_queue_is_left_only_if_it_wastes_time_or_money(self):
        cut = {"cut": True, "choices": [{"finish_reason": None, "message": {"content": "The ev"}}]}
        full = 429, {"error": {"code": 429, "message": "no capacity"}}
        for reply, wait, waste in (((200, cut), 0, 1), (full, 0, 0), (full, 0.6, 1), (None, 1.6, 1), (None, 0, 0)):
            def trouble(service, method, path, body, count, reply=reply, wait=wait):
                if "chat" in path and "flex" in str(body.get("provider")):
                    time.sleep(wait)
                    return reply
            self.limits(QUEUE_SECONDS=1.0 if wait else 60.0)
            self.assertIn("2/2 models: gemini-helium", self.one(trouble))
            self.assertEqual(self.bot.state.slow, waste, (reply, wait))
        twice = 200, {"choices": [{"finish_reason": "stop", "message": {"content": "I cannot decide."}}],
                      "usage": {"cost": 0.09}}
        log = self.one(lambda s, m, path, b, n: twice if "chat" in path and "flex" in str(b.get("provider"))
                       or "chat" in path and "luna" in b["model"] else None)
        self.assertEqual(self.bot.state.slow, 1)               # unreadable, and paid for
        self.assertIn("(half price first): no JSON block", log)
        self.assertIn("(about $0.09 lost)", log)
        self.one(lambda s, m, path, b, n: (400, ["no"]) if path == POST else
                 (200, cut) if "chat" in path and "flex" in str(b.get("provider")) else None)
        self.assertEqual((self.bot.posted, self.bot.state.slow), (0, 1))   # even if nothing could be posted

    def test_only_losses_in_a_row_make_the_bot_leave_the_queue(self):
        state = program.State()
        for answered, slow in ((False, 1), (False, 2), (True, 0), (False, 1), (None, 1)):
            state.queue_did(answered)
            self.assertEqual((state.slow, state.try_queue()), (slow, True))

    def test_answer_cut_in_the_middle_is_asked_again(self):
        cut = []

        def trouble(service, method, path, body, count):
            if "chat" in path and body.get("tools") and "kimi" in body["model"] and not cut:
                cut.append(1)
                return 200, {"cut": True, "model": body["model"], "choices": [
                    {"finish_reason": None, "message": {"content": '{"probability_percent": 97}'}}]}
        self.one(trouble)
        self.assertEqual(len(cut), 1)
        self.assertAlmostEqual(self.world.forecasts[0][1]["probability_yes"], 0.30)

    def test_an_answer_that_ends_with_the_connection_is_kept(self):
        """No line after [DONE], or no [DONE] at all: the answer is complete all the same."""
        text = json.dumps({"probability_percent": 30})
        for end in (b"data: [DONE]", b"data: [DONE]\n", b"data: {}"):
            whole = (b"data: " + json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}],
                                             "usage": {"cost": 0.01}}).encode() + b"\n\n" + end)
            self.one(lambda s, m, path, b, n: (200, whole, {"X-Test": "1"}) if "chat" in path and b.get("tools")
                     else None)
            self.assertEqual(self.world.count["or POST /chat/completions"], 3, end)    # keywords, two members
            self.assertEqual(len(self.world.forecasts), 1)

    def test_an_answer_finished_before_the_line_breaks_is_kept(self):
        def broken():
            yield b"data: " + json.dumps({"choices": [{"delta": {"content": '{"probability_percent": 30}'},
                                                       "finish_reason": "stop"}],
                                          "usage": {"cost": 0.09}}).encode() + b"\n\n"
            time.sleep(0.05)
            raise ConnectionResetError
        log = self.one(lambda s, m, path, b, n: (200, broken) if "chat" in path and b.get("tools") else None)
        self.assertEqual(self.world.count["or POST /chat/completions"], 3)
        self.assertIn("$0.190", log)

    def test_an_error_after_the_start_is_bought_again_once(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and body.get("tools") and "kimi" in body["model"]:
                bought.append(1)
                return 200, {"model": body["model"], "choices": [], "error": {"code": 502, "message": "lost"}}
        bought: list[int] = []
        self.one(trouble)
        self.assertEqual((len(bought), len(self.world.forecasts)), (2, 1))

    def test_error_inside_the_choice(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "helium" in body["model"]:
                return 200, {"choices": [{"finish_reason": "error", "error": {"code": 502, "message": "cut"},
                                          "message": {"content": '{"probability_percent": 99}'}}]}
        self.one(trouble)
        self.assertAlmostEqual(self.world.forecasts[0][1]["probability_yes"], 0.30)

    def test_empty_answers_do_not_count(self):
        self.one(answer=lambda b: "" if "helium" in b["model"] else default_answer(b))
        self.assertAlmostEqual(self.world.forecasts[0][1]["probability_yes"], 0.30)

    def test_no_model_answers(self):
        def trouble(service, method, path, body, count):
            if "chat" in path:
                return 500, {}
        self.one(trouble)
        self.assertEqual((self.world.forecasts, self.bot.failed, self.bot.alerts), ([], 1, []))

    def test_failure_near_the_deadline_alerts(self):
        def trouble(service, method, path, body, count):
            if "chat" in path:
                return 500, {}
        self.one(trouble, now=NOON + timedelta(minutes=90))
        self.assertIn("without a forecast", self.bot.alerts[0])

    def test_failed_search_still_gives_a_forecast(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and body.get("tools"):
                return 500, {}
        log = self.one(trouble)
        self.assertEqual(len(self.world.forecasts), 1)
        self.assertIn("1/2 models", log)                       # the last resort, without any tool

    def test_little_time_left_skips_the_research(self):
        self.one(now=NOON + timedelta(minutes=112))
        self.assertEqual(len(self.world.forecasts), 1)
        self.assertFalse(any(c.get("tools") for c in self.world.calls))

    def test_too_late_does_nothing(self):
        self.one(now=NOON + timedelta(minutes=119, seconds=30))
        self.assertEqual((self.world.forecasts, self.world.calls, self.bot.failed), ([], [], 0))

    def test_unreadable_answer_is_repaired(self):
        def answer(body):
            if "helium" in body["model"]:
                return "I think the chance is about 80 percent."
            if "Copy the final forecast" in body["messages"][-1]["content"]:
                return '{"probability_percent": 80}'
            return default_answer(body)
        self.one(answer=answer)
        self.assertAlmostEqual(self.world.forecasts[0][1]["probability_yes"], (2 * 0.80 + 0.30) / 3, places=4)

    def test_unusable_answers_do_not_leak_in_the_log(self):
        for text in ('{"probability_percent": 4321}', '{"probability_percent": "abc4321"}', "4321 percent"):
            log = self.one(answer=lambda b, t=text: t)
            self.assertEqual((self.world.forecasts, self.bot.failed), ([], 1))
            self.assertNotIn("4321", log)

    def test_lost_reply_does_not_send_the_forecast_twice(self):
        def trouble(service, method, path, body, count):
            if path == POST and count == 1:
                return lambda real: (504, b"gateway timeout")      # saved, but the reply is lost
        self.one(trouble)
        self.assertEqual((len(self.world.forecasts), len(self.world.comments)), (1, 1))

    def test_real_failure_is_sent_again(self):
        def trouble(service, method, path, body, count):
            if path == POST and count == 1:
                return 502, b"bad gateway"
        self.one(trouble)
        self.assertEqual((len(self.world.forecasts), len(self.world.comments)), (1, 1))

    def test_refused_forecast_is_not_bought_again(self):
        def trouble(service, method, path, body, count):
            if path == POST:
                return 400, ["the options 0.123, 0.877 do not add up"]
        log = self.one(trouble)
        self.assertEqual(self.world.count["mc POST " + POST], 2)     # full comment, then one line
        (alert,) = self.bot.alerts                                   # one problem, one alert
        self.assertIn("refused a forecast", alert)
        self.assertNotIn("0.123", log)                               # Metaculus quotes the forecast back
        paid = len(self.world.calls)
        self.bot = self.again()
        self.assertIn("skipped: it already failed", self.go())
        self.assertEqual(len(self.world.calls), paid)

    def test_unusable_answers_are_paid_twice_at_most(self):
        self.one(answer=lambda b: "nothing useful")
        for _ in range(4):
            self.bot = self.again()
            self.go()
        self.assertEqual(sum(c["model"] == config.LAST_RESORT and not c.get("tools")
                             for c in self.world.calls), 2)

    def test_free_failures_are_tried_again_at_every_run(self):
        self.one(lambda s, m, path, b, n: (500, {}) if "chat" in path else None)
        for _ in range(config.PAID_TRIES + 1):
            self.bot = self.again()
            self.go()
        self.bot = self.again()
        self.world.trouble = lambda *a: None
        self.go()
        self.assertEqual(len(self.world.forecasts), 1)

    def test_a_refused_long_comment_is_replaced_by_one_line(self):
        def trouble(service, method, path, body, count):
            if path == POST and len(body["comments"][0]["text"]) > 100:
                return 400, ["bad characters in the comment"]
        self.one(trouble)
        self.assertEqual([c["text"] for c in self.world.comments], ["**Forecast: 30.0% Yes**"])
        self.assertEqual(self.bot.alerts, [])

    def test_a_refused_account_stops_the_spending(self):
        self.start({SEASON: [question(i) for i in range(1, 21)]}, trouble=lambda s, m, path, b, n: (
            (403, {"detail": "You do not have permission"}) if path == POST else None))
        self.go()
        self.assertLess(self.world.count["mc POST " + POST], 11)
        self.assertIn("refused a forecast", self.bot.alerts[0])

    def test_closed_in_the_meantime(self):
        def answer(body):
            self.world.posts[SEASON][0]["question"]["status"] = "closed"
            return default_answer(body)
        self.one(answer=answer)
        self.assertEqual((self.world.forecasts, self.bot.failed, self.bot.alerts), ([], 1, []))

    def test_metaculus_down_when_the_forecast_is_ready(self):
        down = []

        def trouble(service, method, path, body, count):
            if (path == POST or path == "/posts/9001/") and len(down) < 9:
                down.append(1)
                return 503, {"detail": "maintenance"}
        self.one(trouble)
        self.assertEqual((len(self.world.forecasts), len(self.world.comments)), (1, 1))
        self.assertEqual(len(self.world.calls), 3)

    def test_the_forecast_is_posted_even_if_the_question_cannot_be_read_again(self):
        self.limits(POST_SECONDS=2.0)
        self.one(lambda s, m, path, b, n: (503, {}) if path == "/posts/9001/" else None)
        self.assertEqual(len(self.world.forecasts), 1)

    def test_one_tournament_does_not_stop_the_other(self):
        def trouble(service, method, path, body, count):
            if path == "/posts/" and count == 1:
                return 400, {"detail": "no"}
        self.start({SEASON: [question(1)], PRACTICE: [question(2)]}, trouble=trouble,
                   now=datetime(2027, 1, 24, 11, tzinfo=timezone.utc))
        self.go()
        self.assertEqual((self.posted(), self.bot.failed), ([9002], 1))

    def test_a_reply_cut_in_the_middle(self):
        """The connection dies after the headers, on reading and on posting."""
        def trouble(service, method, path, body, count):
            if service == "mc" and count == 1:
                return lambda real: (*real, {"Content-Length": "999999"})
        self.one(trouble)
        self.assertEqual((len(self.world.forecasts), len(self.world.comments)), (1, 1))
        self.assertEqual((self.bot.failed, self.bot.alerts), (0, []))

    def test_a_damaged_error_page_from_the_models(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "helium" in body["model"]:
                return 502, b"<html>", {"Content-Length": "5000"}
        log = self.one(trouble)
        self.assertIn("gemini-4-hydrogen", log)
        self.assertEqual(len(self.world.forecasts), 1)

    def test_an_unknown_shape_of_the_usage_does_not_lose_the_answer(self):
        def trouble(service, method, path, body, count):
            if "chat" in path:
                return lambda real: (200, {**real[1], "usage": {"cost": 0.01, "server_tool_use_details": [3]}})
        self.one(trouble)
        self.assertEqual(len(self.world.forecasts), 1)

    def test_own_forecasts_not_visible_stops_before_paying(self):
        def trouble(service, method, path, body, count):
            if path == "/posts/":
                def without(real):
                    for post in real[1]["results"]:
                        post["question"].pop("my_forecasts")
                    return real
                return without
        self.start({SEASON: [question(1)]}, trouble=trouble)
        code, _, alert, _ = self.whole()
        self.assertEqual((code, self.world.calls), (1, []))
        self.assertIn("unexpected answer", alert)

    def test_a_model_refused_for_its_size_does_not_hide_the_others(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "gemini" in body["model"]:
                return 402, {"error": {"code": 402, "message": "too large", "metadata": {
                    "limit_source": "openrouter_in_flight_budget", "reason": "weight_exceeds_budget"}}}
        log = self.one(trouble)
        self.assertEqual((len(self.world.forecasts), self.bot.alerts), (1, []))
        self.assertIn("too large for this account", log)

    def test_the_key_status_survives_broken_connections(self):
        def cut():
            yield b"{"
            raise ConnectionResetError
        self.one(lambda s, m, path, b, n: (200, cut) if path == "/key" and n <= 3 else None)
        self.assertEqual(len(self.world.forecasts), 1)

    def test_the_guard_in_front_of_metaculus_is_not_metaculus(self):
        """Its refusals pass, whether they come as a web page or as data."""
        for reply in ((429, b"<html>too fast</html>"), (403, b"<html>blocked</html>"),
                      (403, {"status": 403, "error_code": 1020, "cloudflare_error": True})):
            for at in ("/users/me/", "/posts/", POST):
                self.one(lambda s, m, path, b, n, r=reply, at=at: r if path == at and n == 1 else None)
                self.assertEqual((len(self.world.forecasts), self.bot.alerts), (1, []), (reply, at))

    def test_a_server_that_saves_late_does_not_get_two_forecasts(self):
        def trouble(service, method, path, body, count):
            if path == POST and count == 1:
                late = threading.Timer(0.12, self.world.metaculus, (method, path, {}, body, "Token good-token"))
                late.start()
                timers.append(late)
                return 504, b"gateway timeout"
        timers: list[threading.Timer] = []
        self.start({SEASON: [question(1)]}, trouble=trouble)
        self.bot.metaculus.pause = 0.03
        self.go()
        timers[0].join()
        self.assertEqual((len(self.world.forecasts), len(self.world.comments)), (1, 1))

    def test_a_cited_page_that_never_ends(self):
        self.start({SEASON: [question(1, resolution_criteria="See https://example.org/table"), question(2)]})
        self.bot.reader = lambda url: time.sleep(2.5) if "example.org" in url else no_web(url)
        before = config.SOURCES_SECONDS
        config.SOURCES_SECONDS = 0.3
        try:
            start = time.monotonic()
            log = self.go()
        finally:
            config.SOURCES_SECONDS = before
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertEqual(len(self.world.forecasts), 2)
        self.assertIn("cited pages: unexpected TimeoutError", log)

    def test_figures_in_the_wrong_unit_are_corrected(self):
        """The main model answers in thousands: the small model is asked to correct it."""
        def answer(body):
            text = default_answer(body)
            if "percentiles" in text and "helium" in body["model"]:
                return text.replace("35", "0.035").replace("26", "0.026").replace("46", "0.046").replace(
                    "10,", "0.010,").replace("18", "0.018").replace("58", "0.058").replace("74", "0.074")
            return text
        self.start({SEASON: [question(1, "numeric")]}, answer=answer)
        self.go()
        middle = self.world.forecasts[0][1]["continuous_cdf"][70]
        self.assertAlmostEqual(middle, 0.5, delta=0.05)

    def test_tiny_figures_confirmed_by_the_second_reading_are_believed(self):
        values = {"2.5": 0.01, "10": 0.02, "25": 0.03, "50": 0.04, "75": 0.05, "90": 0.06, "97.5": 0.08}
        self.one(answer=lambda b: json.dumps({"percentiles": values, "queries": []}), kind="numeric")
        self.assertEqual(len(self.world.forecasts), 1)

    def test_the_key_status_may_fail_during_a_run(self):
        self.one(lambda s, m, path, b, n: (500, {}) if path == "/key" and n > 1 else None)
        self.assertEqual(len(self.world.forecasts), 1)

    def test_silent_weakening_raises_an_alert(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "helium" in body["model"]:
                return 404, {"error": {"code": 404, "message": "no such model"}}
        self.start({SEASON: [question(i) for i in range(1, config.WEAK_QUESTIONS + 1)]}, trouble=trouble)
        self.go()
        self.assertEqual(len(self.world.forecasts), config.WEAK_QUESTIONS)
        self.assertIn("main AI model", self.bot.alerts[0])

    def test_no_search_at_all_raises_an_alert(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and body.get("tools"):
                return 400, {"error": {"code": 400, "message": "unknown tool"}}
        self.start({SEASON: [question(i) for i in range(1, config.BARE_QUESTIONS + 1)]}, trouble=trouble)
        self.go()
        self.assertEqual(len(self.world.forecasts), config.BARE_QUESTIONS)
        self.assertTrue(any("web search" in a for a in self.bot.alerts))

    def limits(self, **seconds):
        for name, value in seconds.items():
            self.addCleanup(setattr, config, name, getattr(config, name))
            setattr(config, name, value)

    def test_a_queue_that_is_too_slow_is_left_for_the_full_price(self):
        def waiting():
            for _ in range(20):
                yield b": OPENROUTER PROCESSING\n\n"
                time.sleep(0.2)

        def trouble(service, method, path, body, count):
            if "chat" in path and "flex" in str(body.get("provider")):
                queued.append(1)
                return 200, waiting
        queued: list[int] = []
        self.limits(QUEUE_SECONDS=1.0)
        log = self.one(trouble)
        self.assertEqual((len(queued), [c.get("provider") for c in self.helium()]), (1, [None]))
        self.assertIn("2/2 models: gemini-helium $0.010,", log)
        self.assertRegex(log, r"note: gemini-helium \(half price first\): (no reply in time|answer too long)")
        self.assertEqual(self.bot.state.weak, 0)

    def test_research_cut_short_at_full_price_is_not_bought_again(self):
        def waiting():
            for _ in range(20):
                yield b": OPENROUTER PROCESSING\n\n"
                time.sleep(0.2)

        def trouble(service, method, path, body, count):
            if "chat" in path and "gemini" in body["model"]:
                asked.append((body["model"].split("/")[1], "flex" in str(body.get("provider"))))
                return 200, waiting
        asked: list[tuple[str, bool]] = []
        self.limits(QUEUE_SECONDS=1.0, MODEL_CALL_SECONDS=1.0)
        self.one(trouble)
        self.assertEqual(asked, [("gemini-helium", True), ("gemini-helium", False)])     # and no substitute
        self.assertEqual((len(self.world.forecasts), self.bot.state.weak), (1, 1))

    def test_near_the_deadline_the_slow_queue_is_not_used(self):
        self.one(now=NOON + timedelta(minutes=110))
        self.assertFalse(any("flex" in str(c.get("provider")) or c.get("tools") for c in self.world.calls))

    def test_forecast_made_meanwhile_by_another_run(self):
        def answer(body):
            self.world.posts[SEASON][0]["question"]["my_forecasts"] = {"latest": {"forecast_values": [1, 0]}}
            return default_answer(body)
        self.one(answer=answer)
        self.assertEqual((self.world.forecasts, self.world.comments), ([], []))
        self.assertIn("in two places", self.bot.alerts[0])

    def test_one_broken_question_does_not_stop_the_others(self):
        self.start({SEASON: [question(1), question(2)]})
        real = self.bot.metaculus.question

        def broken(post_id):
            if post_id == 9001:
                raise RuntimeError("bug")
            return real(post_id)
        self.bot.metaculus.question = broken
        code, log, alert, _ = self.whole()
        self.assertEqual((code, self.posted()), (1, [9002]))
        self.assertIn("unexpected RuntimeError", log)
        self.assertNotIn("bug", log)
        self.assertIn("RuntimeError", alert)

    def test_missed_question_alerts(self):
        gone = question(1, status="closed", open_time="2027-02-01T07:00:00Z",
                        scheduled_close_time="2027-02-01T10:00:00Z", spot_scoring_time=None)
        self.start({SEASON: [gone]})
        self.go()
        self.assertIn("closed without a forecast: https://www.metaculus.com/questions/9001/", self.bot.alerts[0])
        self.bot = self.again()
        self.go()
        self.assertEqual(self.bot.alerts, [])                  # told once is enough

    def test_scoring_over_but_question_still_open(self):
        self.start({SEASON: [question(1, spot_scoring_time=(NOON - timedelta(minutes=20)).isoformat())]})
        self.go()
        self.assertIn("closed without a forecast", self.bot.alerts[0])

    def test_missed_questions_of_the_last_day_already_resolved_or_not(self):
        for hours, status, told in ((9, "closed", 1), (20, "resolved", 1), (30, "closed", 0)):
            end = NOON - timedelta(hours=hours)
            gone = question(1, status=status, open_time=(end - timedelta(hours=3)).isoformat(),
                            scheduled_close_time=end.isoformat(), spot_scoring_time=None)
            self.start({SEASON: [gone]})
            self.go()
            self.assertEqual(len(self.bot.alerts), told, hours)

    def test_questions_closed_during_a_long_stop_are_all_counted(self):
        def closed(number, days):
            end = NOON - timedelta(days=days)
            return question(number, status="closed", open_time=(end - timedelta(hours=3)).isoformat(),
                            scheduled_close_time=end.isoformat(), spot_scoring_time=None)
        self.start({SEASON: [closed(1, 0.1), closed(2, 1.5), closed(3, 4.9), closed(4, 5.1), closed(5, 3)]})
        self.bot.state.total = [7, 0, int((NOON - timedelta(days=5)).timestamp()), int(NOON.timestamp())]
        self.bot.state.told = [9005]
        self.go()
        self.assertEqual((self.bot.state.total[:2], sorted(self.bot.state.told)), ([7, 3], [9001, 9002, 9003, 9005]))
        self.bot = self.again()
        self.go()
        self.assertEqual((self.bot.state.total[:2], self.bot.alerts), ([7, 3], []))     # each of them once

    def test_questions_of_the_round_before_are_not_missed(self):
        """Until the first day, the address of the practice round leads to the round before."""
        old = question(1, status="closed", open_time="2027-01-10T20:00:00Z",
                       scheduled_close_time="2027-01-10T23:00:00Z", spot_scoring_time=None)
        self.start({PRACTICE: [old]}, now=datetime(2027, 1, 11, 1, tzinfo=timezone.utc))
        self.go()
        self.assertEqual((self.bot.state.total[1], self.bot.alerts), (0, []))

    def test_a_question_that_closes_between_two_lists_is_counted_once(self):
        dates = dict(open_time="2027-02-01T07:00:00Z", spot_scoring_time="2027-02-01T10:00:00Z")
        self.start({SEASON: [question(1, status=status, **dates) for status in ("open", "closed")]})
        self.go()
        self.assertEqual((self.bot.state.total[1], self.bot.alerts[0].count("https:")), (1, 1))

    def test_a_season_of_missed_questions_is_remembered(self):
        """If one were forgotten, it would be counted and told again at every run."""
        state = program.State(json.dumps({"told": list(range(400))}))
        self.assertEqual(program.State(state.text()).told, list(range(400)))

    def test_a_question_forecast_in_time_is_not_missed(self):
        done = question(1, status="closed", open_time="2027-02-01T07:00:00Z",
                        scheduled_close_time="2027-02-01T10:00:00Z", spot_scoring_time=None,
                        my_forecasts={"latest": {"forecast_values": [0.4, 0.6]}})
        self.start({SEASON: [done]})
        self.go()
        self.assertEqual(self.bot.alerts, [])

    def test_the_total_goes_on_from_run_to_run(self):
        gone = question(5, status="closed", open_time="2027-02-01T07:00:00Z",
                        scheduled_close_time="2027-02-01T10:00:00Z", spot_scoring_time=None)
        self.start({SEASON: [question(1), question(2, "multiple_choice"), gone]})
        self.assertIn(" So far, since 01 Feb 11:00 UTC: 2 posted, 1 missed, last forecast 01 Feb 11:00\n", self.whole()[1])
        self.world.posts[SEASON].append(question(3))
        self.bot = self.again()
        self.bot.clock = lambda: NOON + timedelta(minutes=15)
        self.assertIn(" So far, since 01 Feb 11:00 UTC: 3 posted, 1 missed, last forecast 01 Feb 11:15\n", self.whole()[1])

    def test_the_season_is_counted_apart_from_the_practice_round(self):
        self.start()
        for day, hour, line in ((10, 23, ""), (11, 1, "11 Jan 01:00 UTC: 0 posted, 0 missed, last forecast none"),
                                (11, 2, "11 Jan 01:00 UTC: 1 posted, 2 missed, last forecast 11 Jan 02:00"),
                                (24, 2, "11 Jan 01:00 UTC: 1 posted, 2 missed, last forecast 11 Jan 02:00"),
                                (25, 1, "25 Jan 01:00 UTC: 0 posted, 0 missed, last forecast none"),
                                (25, 2, "25 Jan 01:00 UTC: 0 posted, 0 missed, last forecast none")):
            now = datetime(2027, 1, day, hour, tzinfo=timezone.utc)
            self.world.posts.update({SEASON: [], PRACTICE: []})
            if (day, hour) == (11, 2):
                self.world.posts[PRACTICE] = [
                    question(n, status=status, spot_scoring_time=None, open_time=f"2027-01-11T{opened}:00Z",
                             scheduled_close_time=f"2027-01-11T{closes}:00Z")
                    for n, status, opened, closes in ((1, "open", "01:30", "04:30"), (2, "closed", "00:10", "01:10"),
                                                      (3, "closed", "00:20", "01:20"))]
            self.bot, self.out = self.again(), io.StringIO()
            self.bot.clock = lambda now=now: now
            self.assertEqual(self.whole()[1].partition(" So far, since ")[2].strip(), line, now)
            self.assertEqual(len(self.bot.alerts), (day, hour) == (11, 2), now)

    def test_days_of_the_season_without_a_forecast_raise_an_alert(self):
        opens = datetime(2027, 1, 25, tzinfo=timezone.utc)
        for days, last, told in ((4.9, 0, []), (5, 0, ["5 days"]), (5.9, 0, ["5 days"]), (6.1, 0, []), (10, 0, ["10 days"]),
                                 (20, 15.1, []), (20, 15, ["5 days"])):
            self.start({}, now=opens + timedelta(days=days))
            self.bot.state.total = [9, 0, int(opens.timestamp()), last and int((opens + timedelta(days=last)).timestamp())]
            alert = self.whole()[2]
            self.assertEqual([a.split("for ")[1].split(":")[0] for a in alert.splitlines()], told, days)

    def test_a_forecast_ends_the_silence_and_a_quiet_practice_round_is_normal(self):
        self.start({SEASON: [question(1)]})
        self.bot.state.total = [9, 0, *[int((NOON - timedelta(days=n)).timestamp()) for n in (7, 5)]]
        self.go()
        self.assertEqual((self.posted(), self.bot.alerts), ([9001], []))
        for day in (21, 24):                                   # on the 24th, the season is already being watched
            now = datetime(2027, 1, day, 12, tzinfo=timezone.utc)
            self.start({}, now=now)
            self.bot.state.total = [60, 0, *[int((now - timedelta(days=n)).timestamp()) for n in (10, 5)]]
            self.go()
            self.assertEqual((self.bot.alerts, self.bot.state.total[0]), ([], 60), day)

    def test_a_stalled_model_does_not_block_the_bot(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "helium" in body["model"]:
                time.sleep(8)
        self.limits(QUEUE_SECONDS=1.0, MODEL_CALL_SECONDS=1.0)
        start = time.monotonic()
        log = self.one(trouble)
        self.assertLess(time.monotonic() - start, 6)           # the queue, the full price, then the substitute
        self.assertIn("2/2 models: gemini-4-hydrogen", log)
        self.assertEqual(len(self.world.forecasts), 1)


class Modes(Case):
    def test_check_spends_nothing(self):
        self.start({config.TEST_AREA: json.loads(json.dumps(ALL))})
        log = self.go("check")
        self.assertIn("Testing area (bot-testing-area): 4 open", log)
        self.assertEqual((self.world.calls, self.world.forecasts), ([], []))

    def test_check_refuses_a_human_token(self):
        self.start({config.TEST_AREA: []}, me={"is_bot": False})
        with self.assertRaisesRegex(program.Setup, "human"):
            self.go("check")

    def test_check_refuses_a_secondary_bot(self):
        self.start(me={"is_bot": True, "is_primary_bot": False})
        with self.assertRaisesRegex(program.Setup, "primary"):
            self.go("check")

    def test_check_reads_the_two_tournaments(self):
        past = question(8, status="closed", spot_scoring_time="2027-02-01T12:00:00Z")
        self.start({PRACTICE: [question(7), past, question(9, status="resolved")]},
                   now=datetime(2027, 1, 12, tzinfo=timezone.utc))
        log = self.go("check")
        self.assertIn(f"Practice round ({PRACTICE}): 1 open question(s) readable", log)
        self.assertIn("opened 01 Feb 2027 10:00, counts until 01 Feb 2027 13:00, closes 01 Feb 2027 13:00 UTC", log)
        self.assertIn("1 past question(s) counted for 120 minutes, open for 180", log)
        self.assertIn("1 past question(s) counted for 180 minutes, open for 180", log)
        del self.world.posts[SEASON]
        self.assertIn("not visible yet", self.go("check"))
        del self.world.posts[PRACTICE]
        self.assertEqual(self.whole("check")[0], 1)

    def test_a_human_token_is_caught_before_paying(self):
        self.start(me={"is_bot": False})
        code, _, alert, _ = self.whole()
        self.assertEqual((code, self.world.calls), (1, []))
        self.assertIn("human", alert)

    def test_a_blocked_machine_is_not_a_refused_key(self):
        self.start(trouble=lambda s, m, path, b, n: (403, b"<html>Just a moment</html>") if s == "mc" else None)
        code, _, alert, state = self.whole()
        self.assertEqual((code, alert), (1, ""))
        self.assertEqual(json.loads(state)["down"], 1)

    def test_a_lasting_outage_raises_an_alert(self):
        self.start(trouble=lambda s, m, path, b, n: (503, {}) if path == "/posts/" else None)
        state = ""
        for run in range(1, config.OUTAGE_RUNS + 1):
            self.bot = program.Bot(self.bot.metaculus, self.bot.llm, clock=self.bot.clock, reader=no_web,
                                   state=program.State(state))
            code, _, alert, state = self.whole()
            self.assertEqual((code, bool(alert)), (1, run >= config.OUTAGE_RUNS), run)

    def test_a_refused_list_raises_an_alert_at_once(self):
        for status, reply in ((400, {"tournaments": ["unknown"]}), (404, {}), (200, {"other": 1})):
            self.start(trouble=lambda s, m, path, b, n, r=(status, reply): r if path == "/posts/" else None)
            code, _, alert, _ = self.whole()
            self.assertEqual((code, bool(alert)), (1, True), status)

    def test_a_damaged_state_is_ignored(self):
        for text in ("", "{", "[]", "3", '{"tries": 3, "told": "x", "down": null}', '{"tries": {"1": "a"}}',
                     '{"bill": 3, "slow": "x"}', '{"bill": [1, 2]}', '{"bill": ["a", 1, 2]}', '{"bill": [1, null, 2]}',
                     '{"total": 3}', '{"total": [1, 2, 3]}', '{"total": [1, 2, 3, "a"]}', '{"total": [1, 2, 3, 1e300]}',
                     '{"total": [1, 2, NaN, 3]}', '{"total": [1, 2, -1e300, 3]}'):
            state = program.State(text)
            self.assertEqual((state.tries, state.told, state.down, state.slow, state.bill, state.total),
                             ({}, [], 0, 0, [0, 0.0, 0.0], [0, 0, 0, 0]), text)

    def test_the_log_appears_line_by_line(self):
        self.start()
        with mock.patch("builtins.print") as printed:          # a run that is killed must leave its last lines
            self.bot.say("one line")
        self.assertTrue(printed.call_args.kwargs.get("flush"))
        self.assertIn("/questions/9001/ started | economy\n", self.go())

    def test_check_refuses_a_wrong_token(self):
        self.start({config.TEST_AREA: []}, token="wrong")
        with self.assertRaisesRegex(program.Setup, "METACULUS_TOKEN"):
            self.go("check")

    def test_price_mode_makes_one_short_search_in_the_queue_and_shows_the_bill(self):
        self.start({SEASON: [question(1)], config.TEST_AREA: [question(2)]})
        log = self.go("price")
        (call,) = self.world.calls
        self.assertEqual(call["provider"], config.FULL.forecasters[0].half_price)
        self.assertEqual([tool["parameters"]["max_uses"] for tool in call["tools"]], [1])
        self.assertEqual((call["max_tokens"], call["reasoning"]["effort"]), (4000, "low"))
        self.assertEqual(call["stop_server_tools_when"], [{"type": "step_count_is", "step_count": 3}])
        self.assertIn('google/gemini-helium: $0.0100 for {"cost": 0.01, "server_tool_use_details"', log)
        self.assertEqual(self.world.forecasts, [])
        self.world.key["limit_remaining"] = 0.05
        with self.assertRaisesRegex(program.Setup, "not enough money"):
            self.go("price")
        self.assertEqual(self.whole("price")[0], 1)
        self.assertEqual(len(self.world.calls), 1)

    def test_price_mode_never_buys_twice(self):
        def trouble(service, method, path, body, count):
            if "chat" in path:
                asked.append(body["model"])
                return 200, {"cut": True, "choices": [{"finish_reason": None, "message": {"content": "The"}}]}
        asked: list[str] = []
        self.start(trouble=trouble)
        self.assertEqual((self.whole("price")[0], asked), (1, ["google/gemini-helium"]))

    def test_test_mode_takes_one_question_of_each_type(self):
        self.start({config.TEST_AREA: json.loads(json.dumps(ALL)) + [question(5), question(6, "numeric")]})
        self.go("test")
        self.assertEqual(self.posted(), [9001, 9002, 9003, 9004])

    def test_a_silence_that_starts_late_ends_at_the_deadline(self):
        def slow():
            for _ in range(8):
                yield b": OPENROUTER PROCESSING\n\n"
                time.sleep(0.2)
            time.sleep(4)

        def trouble(service, method, path, body, count):
            if "chat" in path and "flex" in str(body.get("provider")):
                return 200, slow
        self.start({SEASON: [question(1)]}, trouble=trouble)
        before = config.QUEUE_SECONDS
        config.QUEUE_SECONDS = 2.0
        try:
            start = time.monotonic()
            self.go()
        finally:
            config.QUEUE_SECONDS = before
        self.assertLess(time.monotonic() - start, 3.2)
        self.assertEqual(len(self.world.forecasts), 1)

    def test_headers_that_arrive_late_do_not_double_the_limit(self):
        def nothing():
            time.sleep(4)
            yield b""

        def trouble(service, method, path, body, count):
            if "chat" in path and "flex" in str(body.get("provider")):
                time.sleep(1.6)
                return 200, nothing
        self.start({SEASON: [question(1)]}, trouble=trouble)
        before = config.QUEUE_SECONDS
        config.QUEUE_SECONDS = 2.0
        try:
            start = time.monotonic()
            self.go()
        finally:
            config.QUEUE_SECONDS = before
        self.assertLess(time.monotonic() - start, 3.2)

    def test_a_silent_model_is_not_asked_the_same_twice(self):
        def trouble(service, method, path, body, count):
            if "chat" in path and "kimi" in body["model"]:
                asked.append(1)
                time.sleep(1.5)
        asked: list[int] = []
        self.start({SEASON: [question(1)]}, trouble=trouble)
        self.bot.llm._silence = 1.0
        self.go()
        self.assertEqual((len(asked), len(self.world.forecasts)), (1, 1))

    def test_test_mode_ignores_scoring_times(self):
        old = dict(spot_scoring_time="2027-01-05T00:00:00Z", open_time="2027-01-01T00:00:00Z")
        self.start({config.TEST_AREA: [question(1, **old), question(2, "numeric", **old)]})
        code, log, _, _ = self.whole("test")
        self.assertEqual((code, self.posted()), (1, [9001, 9002]))
        self.assertIn("no open multiple choice question", log)

    def test_test_mode_uses_the_full_tier_even_with_a_small_limit(self):
        self.start({config.TEST_AREA: [question(1)]})
        self.world.key.update(limit=10, limit_remaining=10.0)
        self.assertIn("| full | 3/3 models", self.go("test"))

    def test_test_mode_needs_a_little_money(self):
        self.start({config.TEST_AREA: [question(1)]})
        self.world.key.update(limit=10, limit_remaining=1.20)  # the four questions can cost that much
        with self.assertRaisesRegex(program.Setup, r"at least \$1\.25"):
            self.go("test")

    def test_test_mode_can_be_repeated(self):
        self.start({config.TEST_AREA: json.loads(json.dumps(ALL))})
        self.go("test")
        self.go("test")
        self.assertEqual(len(self.world.forecasts), 8)


if __name__ == "__main__":
    unittest.main()
