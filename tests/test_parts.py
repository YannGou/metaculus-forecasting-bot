"""The parts taken one by one: curves, answers, budget, dates, web pages."""
from __future__ import annotations

import json
import random
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from forecaster import answers, budget, config, prompts, sources
from forecaster.answers import BadAnswer
from forecaster.distribution import Scale, cdf_from_percentiles, quantile
from forecaster.metaculus import parse_post

from . import REAL
from .fake import question, server_check


def q(kind="binary", **more):
    return parse_post(question(1, kind, **more))


def numeric(low, high, open_low, open_high, zero=None, steps=200, kind="numeric"):
    return question(1, kind, scaling={"range_min": low, "range_max": high, "zero_point": zero,
                                      "inbound_outcome_count": steps}, inbound_outcome_count=steps,
                    open_lower_bound=open_low, open_upper_bound=open_high)


class Curves(unittest.TestCase):
    def test_random_forecasts_are_all_accepted_by_the_server_rules(self):
        dice = random.Random(5)
        for case in range(1500):
            low = dice.uniform(-1000, 1000)
            width = 10 ** dice.uniform(-2, 6)
            zero = low - width * dice.uniform(0.001, 1) if dice.random() < 0.3 else None
            steps = dice.choice([200, 200, 200, 5, 11, 30, 41, 90])
            post = numeric(low, low + width, dice.random() < 0.5, dice.random() < 0.5, zero, steps,
                           "numeric" if steps == 200 else "discrete")
            item = parse_post(post)
            middle = low + width * dice.uniform(-0.3 if item.scale.open_low else 0,
                                                1.3 if item.scale.open_high else 1)
            spread = width * 10 ** dice.uniform(-6, 0.3)
            curves = []
            for _ in range(dice.choice([1, 2, 3])):
                shift = middle + spread * dice.uniform(-1, 1)
                points = {p: shift + spread * z for p, z in
                          ((2.5, -2.0), (10, -1.3), (25, -0.7), (50, 0.0), (75, 0.7), (90, 1.3), (97.5, 2.0))}
                curves.append((cdf_from_percentiles(points, item.scale), dice.choice([1, 2])))
            final = answers.combine(item, curves)
            reason = server_check(post["question"], answers.payload(item, final))
            self.assertIsNone(reason, f"case {case}: {reason}")

    def test_percentiles_are_given_back(self):
        scale = Scale(0, 100, False, False, None, 200)
        points = {2.5: 10, 10: 18, 25: 26, 50: 35, 75: 46, 90: 58, 97.5: 74}
        curve = cdf_from_percentiles(points, scale)
        for percent, value in points.items():
            self.assertAlmostEqual(quantile(curve, scale, percent / 100), value, delta=1.5)

    def test_a_surprise_just_outside_the_interval_is_not_ruined(self):
        """Beyond the 97.5% point the probability fades out instead of stopping dead."""
        scale = Scale(0, 100, False, False, None, 200)
        curve = cdf_from_percentiles({2.5: 40, 10: 43, 25: 46, 50: 50, 75: 54, 90: 57, 97.5: 60}, scale)
        steps = [b - a for a, b in zip(curve, curve[1:])]
        uniform = 1 / 200
        self.assertGreater(steps[123], 0.4 * uniform)          # one interval further (62)
        self.assertGreater(steps[134], 1.5 * 0.01 / 200)       # still above the minimum at 67
        self.assertGreater(steps[100], 5 * uniform)            # and the centre keeps its weight

    def test_the_same_value_everywhere(self):
        """A model that is certain gives the steepest accepted curve, around the right step."""
        for kind, value in (("numeric", 50), ("discrete", 5)):
            post = question(1, kind)
            item = parse_post(post)
            curve = cdf_from_percentiles({p: value for p in (2.5, 10, 25, 50, 75, 90, 97.5)}, item.scale)
            final = answers.combine(item, [(curve, 1)])
            self.assertIsNone(server_check(post["question"], answers.payload(item, final)))
            steps = [b - a for a, b in zip(final, final[1:])]
            at = item.scale.to_location(value) * item.scale.steps
            self.assertLess(abs(steps.index(max(steps)) + 0.5 - at), 4)

    def test_logarithmic_scale(self):
        scale = Scale(1, 1000, False, False, 0.0, 200)
        self.assertAlmostEqual(scale.to_value(0.5), 1000 ** 0.5, places=6)
        self.assertAlmostEqual(scale.to_location(1000 ** 0.5), 0.5, places=9)

    def test_probability_beyond_an_open_bound(self):
        post = numeric(0, 100, True, True)
        item = parse_post(post)
        curve = cdf_from_percentiles({2.5: 80, 10: 90, 25: 100, 50: 110, 75: 120, 90: 130, 97.5: 140}, item.scale)
        final = answers.combine(item, [(curve, 1)])
        self.assertAlmostEqual(1 - final[-1], 0.75, delta=0.03)
        self.assertGreaterEqual(final[0], 0.009)


class Reading(unittest.TestCase):
    def test_binary(self):
        self.assertAlmostEqual(answers.read(q(), 'text {"a": 1} ```json\n{"probability_percent": "97.5%"}\n```'), 0.975)
        for bad in ("no number", '{"probability_percent": 130}', '{"probability_percent": null}',
                    '{"probability_percent": true}', '{"probability_percent": NaN}', '{"probability": 0.3}'):
            with self.assertRaises(BadAnswer, msg=bad):
                answers.read(q(), bad)

    def test_the_last_json_counts(self):
        text = '{"probability_percent": 10} on reflection {"probability_percent": 20}'
        self.assertAlmostEqual(answers.read(q(), text), 0.20)

    def test_a_damaged_final_answer_does_not_bring_back_a_draft(self):
        with self.assertRaises(BadAnswer):
            answers.read(q(), '{"probability_percent": 10} finally ```json\n{"probability_percent": 80,,}\n```')

    def test_a_damaged_final_answer_in_other_quotes(self):
        for final in ("{'probability_percent': 80}", "{\u201cprobability_percent\u201d: 80}"):
            with self.assertRaises(BadAnswer):
                answers.read(q(), '{"probability_percent": 10} finally ' + final)

    def test_commas(self):
        for text, value in (("12,000", 12000), ("-1,234,567.5", -1234567.5), ("97.5%", 97.5), ("7", 7)):
            self.assertEqual(answers.to_number(text), value)
        for text in ("3,5", "0,420", "1,23", "12,0000", "1.234,5"):
            with self.assertRaises(BadAnswer, msg=text):
                answers.to_number(text)

    def test_a_note_after_the_answer_does_not_hide_it(self):
        for note in ('{"note": 1}', "This probability_percent is my final answer."):
            self.assertAlmostEqual(answers.read(q(), '{"probability_percent": 40} ' + note), 0.40)

    def test_a_fraction_is_not_read_as_a_percentage(self):
        with self.assertRaises(BadAnswer):
            answers.read(q(), '{"probability_percent": 0.62}')

    def test_extreme_probabilities_are_limited(self):
        self.assertEqual(answers.combine(q(), [(0.0, 1)]), 0.02)
        self.assertEqual(answers.combine(q(), [(1.0, 1)]), 0.98)

    def test_options(self):
        item = q("multiple_choice", options=["0-5", "≥ 6 (or more)", "None"])
        good = answers.read(item, '{"probabilities_percent": {"0-5": 60, "≥ 6 (or more)": "35", "none": 5}}')
        self.assertAlmostEqual(good["None"], 0.05)
        for bad in ('{"probabilities_percent": {"0-5": 60, "None": 40}}',
                    '{"probabilities_percent": {"0-5": 60, "≥ 6 (or more)": 35, "None": 5, "Extra": 0}}',
                    '{"probabilities_percent": {"0-5": 0.6, "≥ 6 (or more)": 0.35, "None": 0.05}}'):
            with self.assertRaises(BadAnswer, msg=bad):
                answers.read(item, bad)
        final = answers.combine(item, [({"0-5": 1.0, "≥ 6 (or more)": 0.0, "None": 0.0}, 1)])
        self.assertGreaterEqual(min(final.values()), 0.01)
        self.assertAlmostEqual(sum(final.values()), 1, places=9)

    def test_many_options(self):
        names = [f"Option {i}" for i in range(80)]
        post = question(1, "multiple_choice", options=names)
        item = parse_post(post)
        final = answers.combine(item, [({n: float(n == "Option 3") for n in names}, 1)])
        self.assertIsNone(server_check(post["question"], answers.payload(item, final)))

    def test_wrong_unit_is_refused(self):
        item = parse_post(numeric(0, 100, False, True))
        values = '"2.5": 1e6, "10": 2e6, "25": 3e6, "50": 4e6, "75": 5e6, "90": 6e6, "97.5": 7e6'
        with self.assertRaises(BadAnswer):
            answers.read(item, '{"percentiles": {%s}}' % values)

    def test_a_unit_too_small_is_refused(self):
        item = parse_post(numeric(20000, 60000, True, True))
        values = '"2.5": 30, "10": 32, "25": 35, "50": 40, "75": 42, "90": 45, "97.5": 50'
        with self.assertRaises(BadAnswer):
            answers.read(item, '{"percentiles": {%s}}' % values, strict=False)

    def test_thousands_on_a_range_that_starts_at_zero(self):
        item = parse_post(numeric(0, 500000, False, True))
        values = '"2.5": 380, "10": 390, "25": 400, "50": 420, "75": 450, "90": 480, "97.5": 560'
        with self.assertRaises(BadAnswer):
            answers.read(item, '{"percentiles": {%s}}' % values)
        answers.read(item, '{"percentiles": {%s}}' % values, strict=False)

    def test_a_median_well_beyond_an_open_bound_is_accepted(self):
        item = parse_post(numeric(0, 100, False, True))
        values = '"2.5": 200, "10": 220, "25": 250, "50": 300, "75": 350, "90": 380, "97.5": 420'
        curve = answers.read(item, '{"percentiles": {%s}}' % values)
        self.assertGreater(1 - curve[-1], 0.9)

    def test_accents_do_not_matter_in_options(self):
        item = q("multiple_choice", options=["São Paulo", "Bogotá"])
        good = answers.read(item, '{"probabilities_percent": {"Sao Paulo": 60, "Bogota": 40}}')
        self.assertAlmostEqual(good["São Paulo"], 0.6)

    def test_rough_totals_are_brought_back_to_100(self):
        item = q("multiple_choice", options=["A", "B"])
        self.assertAlmostEqual(answers.read(item, '{"probabilities_percent": {"A": 60, "B": 20}}')["A"], 0.75)

    def test_the_floor_is_smaller_with_many_options(self):
        many = {str(i): float(i == 0) for i in range(20)}
        final = answers.with_floor(many, config.OPTION_FLOOR)
        self.assertGreater(final["0"], 0.94)
        self.assertGreater(min(final.values()), 0.0009)

    def test_decreasing_percentiles_are_refused(self):
        item = parse_post(numeric(0, 100, False, True))
        with self.assertRaises(BadAnswer):
            answers.read(item, '{"percentiles": {"2.5": 50, "10": 40, "25": 30, "50": 20, "75": 10, "90": 5, "97.5": 1}}')

    def test_discrete_values(self):
        item = q("discrete")
        self.assertEqual(item.values(), [float(i) for i in range(11)])
        curve = answers.read(item, '{"values_percent": {"0": 50, "1": 30, "2": 15}, "above_percent": 5}')
        self.assertAlmostEqual(curve[1], 0.5, delta=0.02)
        self.assertAlmostEqual(1 - curve[-1], 0.05, delta=0.01)
        with self.assertRaises(BadAnswer):
            answers.read(item, '{"values_percent": {"0": 50, "1.5": 50}}')

    def test_every_prompt_can_be_written(self):
        now = datetime(2027, 2, 1, tzinfo=timezone.utc)
        for kind in ("binary", "multiple_choice", "numeric", "discrete"):
            item = q(kind, unit="points")
            for text in (prompts.forecast(item, now, "", 3, 3), prompts.forecast(item, now, ""),
                         prompts.keywords(item), prompts.repair(item, "text")):
                self.assertIn(item.title if "Copy the final" not in text else "JSON", text)
            self.assertIn("at most 3 web searches", prompts.forecast(item, now, "", 3, 3))


class Budget(unittest.TestCase):
    def test_spending_follows_the_plan_to_the_last_day(self):
        """Simulate the season when real costs are higher or lower than expected."""
        for factor in (0.6, 1.0, 1.5, 2.5):
            left, missed = 43.0, 0
            for i in range(config.SEASON_QUESTIONS):
                now = config.SEASON.first_day + timedelta(days=96 * i / config.SEASON_QUESTIONS)
                tier = budget.choose_tier(now, left, 50 - left, False)
                if tier is None:
                    missed += 1
                else:
                    left -= tier.expected_cost * factor
            self.assertGreaterEqual(left, -0.2, factor)
            # at 2.5 times the expected cost, even the cheapest tier cannot cover every question
            self.assertLessEqual(missed, 0 if factor <= 1.5 else 85, factor)

    def test_practice_never_eats_the_season(self):
        now = datetime(2027, 1, 15, tzinfo=timezone.utc)
        self.assertIsNone(budget.choose_tier(now, 44.0, config.PRACTICE_CAP_USD, True))
        self.assertEqual(budget.choose_tier(now, 50.0, 0.0, True), config.ECONOMY)
        self.assertEqual(budget.choose_tier(now, 46.0, 4.0, True), config.MINIMAL)
        self.assertIsNone(budget.choose_tier(now, 44.05, 5.95, True))

    def test_time_limits_fit_together(self):
        # a question gets 5/6 of its time for research: the free sources, then the slow queue, then the full price
        self.assertGreaterEqual(config.QUESTION_SECONDS * 5 / 6,
                                config.SOURCES_SECONDS + config.QUEUE_SECONDS + 5 * 60)
        # the longest answer has the time to arrive, even at 30 tokens per second, and is not cut: on 30 December
        # 2026, Helium needed 12,165 tokens for one question out of four, and DeepSeek was cut at 16,000
        needed = {"google/gemini-helium": 12165, "deepseek/deepseek-v4.1-flash-1214": 16000}
        for member in (m for tier in config.TIERS for m in tier.forecasters):
            self.assertLess(member.max_tokens / 30, min(config.MODEL_CALL_SECONDS, config.QUEUE_SECONDS))
            self.assertGreater(member.max_tokens, 1.5 * needed.get(member.model, 0))
        # the last question started must end, and be posted, before the run is stopped after 90 minutes
        self.assertLess(config.RUN_SECONDS + config.QUESTION_SECONDS, config.JOB_SECONDS)
        self.assertLess(config.JOB_SECONDS, 90 * 60)
        # two full waves of questions, and the pause before the next run, fit in the three hours of a question
        self.assertLess(2 * (config.RUN_SECONDS + config.QUESTION_SECONDS) + 15 * 60, 180 * 60)

    def test_nothing_left(self):
        self.assertIsNone(budget.choose_tier(datetime(2027, 3, 1, tzinfo=timezone.utc), 0.05, 49.95, False))


class Calendar(unittest.TestCase):
    def test_the_real_one_makes_sense(self):
        season, practice = REAL
        self.assertNotEqual(season.slug, practice.slug)
        self.assertLess(practice.first_day, practice.last_day)
        self.assertLessEqual(practice.last_day, season.first_day)      # one key pays for both: never at the same time
        self.assertTrue(80 <= (season.last_day - season.first_day).days <= 130)


class Dates(unittest.TestCase):
    def test_the_earliest_end_counts(self):
        item = q(spot_scoring_time="2027-02-01T12:00:00Z")
        self.assertEqual(item.deadline.hour, 12)

    def test_an_end_before_the_opening_is_ignored(self):
        item = q(spot_scoring_time="2027-02-01T09:00:00Z")
        self.assertEqual(item.deadline.hour, 13)

    def test_no_dates_at_all(self):
        item = q(open_time=None, scheduled_close_time=None, spot_scoring_time=None)
        self.assertGreater(item.seconds_left(datetime.now(timezone.utc)), 1e6)


class Web(unittest.TestCase):
    def test_private_addresses_are_refused(self):
        for url in ("http://127.0.0.1/", "http://localhost/", "http://169.254.169.254/latest/meta-data/",
                    "http://[::1]/", "file:///etc/passwd", "ftp://example.org/x", "http://10.0.0.1/"):
            with self.assertRaises((OSError, ValueError), msg=url):
                sources.read(url)

    def test_links(self):
        text = "See [the table](https://example.org/a?b=1), https://example.org/c. And https://example.org/c again"
        self.assertEqual(sources.links(text), ["https://example.org/a?b=1", "https://example.org/c"])

    def test_odd_servers(self):
        """Endless redirect, compressed page, accent in the address, file longer than the limit."""
        class Odd(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                asked.append(self.path)
                self.send_response(302 if self.path == "/move" else 200)
                self.send_header("Location", "/end")
                self.send_header("Content-Type", "text/plain")
                if self.path == "/zip":
                    self.send_header("Content-Encoding", "gzip")
                self.end_headers()
                try:
                    for _ in range(40 if self.path == "/move" else 1):
                        self.wfile.write(b"row 2001\n" * 50)
                        self.wfile.flush()
                        time.sleep(0.05 if self.path == "/move" else 0)
                except OSError:
                    pass
        asked: list[str] = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), Odd)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with mock.patch.object(sources, "_public", lambda url: True):
                start = time.monotonic()
                self.assertIn("row 2001", sources.read(base + "/move")[1])
                self.assertLess(time.monotonic() - start, 1)
                with self.assertRaises(OSError):
                    sources.read(base + "/zip")
                sources.read(base + "/wiki/S\u00e3o_Paulo?q=a%20b")
                self.assertEqual(asked[-1], "/wiki/S%C3%A3o_Paulo?q=a%20b")
                self.assertNotIn("not read", sources.read(base + "/x")[1])
                self.assertTrue(sources.read(base + "/x", limit=100)[1].endswith("was not read ...]"))
        finally:
            server.shutdown()
            server.server_close()

    def test_difficult_links(self):
        text = ("[x](https://example.org/wiki/Mercury_(planet)), (https://example.org/d), https://[bad/ "
                "https://example.org/e?a=1&amp;b=2&copy=3")
        self.assertEqual(sources.links(text), ["https://example.org/wiki/Mercury_(planet)",
                                               "https://example.org/d", "https://example.org/e?a=1&b=2&copy=3"])

    def test_fred_with_a_short_history(self):
        rows = "\n".join(f"2026-{1 + i // 28:02d}-{1 + i % 28:02d},{i * 2}" for i in range(100))
        text = sources.fred("ABC", lambda url: ("text/csv", "date,ABC\n" + rows))
        self.assertIn("last 99: median 2,", text)

    def test_long_pages_keep_their_end(self):
        page = "<p>" + "start " * 2000 + "</p><p>latest figure 42</p>"
        (_, text), = sources.cited_pages(["https://example.org"], reader=lambda url: ("text/html", page))
        self.assertTrue(text.startswith("start") and text.endswith("latest figure 42"))
        self.assertLess(len(text), 6100)

    def test_a_page_cut_inside_a_tag_says_so(self):
        page = "<p>" + "useful text " * 50 + "</p><a href='x" + sources.CUT
        self.assertTrue(sources.page_text("text/html", page).endswith("was not read ...]"))

    def test_a_header_that_is_never_closed_does_not_hide_the_page(self):
        page = "<header><p>menu</p>" + "<p>useful text</p>" * 50 + "<script>var hidden</script>"
        text = sources.page_text("text/html", page)
        self.assertIn("useful text", text)
        self.assertNotIn("hidden", text)

    def test_markets_show_their_closing_date(self):
        market = {"id": 1, "probability": 0.4, "question": "Rain?", "uniqueBettorCount": 30}
        for closing, shown in ((1800000000000, "closes 15 January 2027"), (None, "30 traders)"), (1e30, "30 traders)")):
            found = sources.manifold(["rain"], lambda url: ("application/json",
                                                            json.dumps([{**market, "closeTime": closing}])))
            self.assertIn(shown, found[0])


if __name__ == "__main__":
    unittest.main()
