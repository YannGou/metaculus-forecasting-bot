"""The bot as a cron job on Render, with a small stand-in for the Key Value instance."""
from __future__ import annotations

import contextlib
import io
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import on_render
from on_render import DAY, Memory

NOON = datetime(2027, 2, 1, 12, 0, tzinfo=timezone.utc).timestamp()
MORNING = datetime(2027, 2, 2, 8, 3, tzinfo=timezone.utc).timestamp()
BEFORE = datetime(2027, 1, 4, 12, 0, tzinfo=timezone.utc).timestamp()   # no tournament yet: time for the tests
AFTER = datetime(2027, 5, 3, tzinfo=timezone.utc).timestamp()
HERE = Path(on_render.__file__).resolve().parent


class FakeKeyValue(socketserver.ThreadingTCPServer):
    """Understands GET key, and SET key value [NX EX seconds]."""
    allow_reuse_address = daemon_threads = True

    def __init__(self) -> None:
        self.values, self.commands, self.refuse, self.full = {}, [], 0, False
        super().__init__(("127.0.0.1", 0), Answer)
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    @property
    def url(self) -> str:
        return f"redis://127.0.0.1:{self.server_address[1]}"


class Answer(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        store = self.server
        words = []
        for _ in range(int(self.rfile.readline()[1:])):
            size = int(self.rfile.readline()[1:])
            words.append(self.rfile.read(size + 2)[:-2])
        store.commands.append(words[0].decode())
        if store.refuse:
            store.refuse -= 1
            self.wfile.write(b"-LOADING the instance is starting\r\n")
        elif store.full and words[0] == b"SET":
            self.wfile.write(b"-OOM command not allowed\r\n")
        elif words[0] == b"GET":
            value = store.values.get(words[1])
            self.wfile.write(b"$-1\r\n" if value is None else b"$%d\r\n%s\r\n" % (len(value), value))
        elif b"NX" in words and words[1] in store.values:
            self.wfile.write(b"$-1\r\n")
        else:
            store.values[words[1]] = words[2]
            self.wfile.write(b"+OK\r\n")


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self.store = FakeKeyValue()
        self.addCleanup(self.store.server_close)
        self.addCleanup(self.store.shutdown)
        self.memory = Memory(self.store.url, pause=0.01)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.calls: list[tuple[str, str]] = []             # (mode, state received)

    def bot(self, code=0, alerts=(), state="{}", crash=False):
        def program(argv):
            self.calls.append((argv[1], os.environ.get("BOT_STATE", "")))
            if crash:
                raise RuntimeError("out of order")
            Path("state.json").write_text(state)
            if alerts:
                Path("alert.txt").write_text("".join(f"- {text}\n" for text in alerts))
            return code
        return program

    def go(self, mode="run", now=NOON, memory=None, **bot):
        """One run in a new folder, as on Render: (exit code, log)."""
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(out), \
                mock.patch.dict(os.environ, {"BOT_MODE": mode}):
            here = os.getcwd()
            os.chdir(folder)
            try:
                code = on_render.main(memory or self.memory, self.bot(**bot), now)
            finally:
                os.chdir(here)
        return code, out.getvalue()


class TheRuns(Case):
    def test_each_run_receives_the_state_of_the_one_before(self):
        self.go(state='{"tries": {"7": 1}, "é": "\\n"}')
        self.go(state="second")
        self.go()
        self.assertEqual([state for _, state in self.calls], ["", '{"tries": {"7": 1}, "é": "\\n"}', "second"])

    def test_a_good_run_sends_no_mail(self):
        self.assertEqual(self.go()[0], 0)

    def test_a_problem_is_mailed_once_a_day(self):
        alert = {"alerts": ["the key is refused"]}
        codes = [self.go(now=NOON + hours * 3600, **alert)[0] for hours in (0, 0.25, 23.9, 24, 24.25)]
        self.assertEqual(codes, [1, 0, 0, 1, 0])

    def test_another_problem_is_mailed_at_once(self):
        self.go(alerts=["the key is refused"])
        code, log = self.go(now=NOON + 900, alerts=["the key is refused", "a question was missed"])
        self.assertEqual(code, 1)
        self.assertIn("TO THE OWNER: a question was missed", log)
        self.assertNotIn("TO THE OWNER: the key is refused", log)

    def test_the_same_problem_with_other_questions_is_mailed_once_a_day(self):
        def missed(i):
            return {"now": NOON + i * 900, "alerts": [f"closed without a forecast: https://example.org/{i}/"]}
        self.assertEqual([self.go(**missed(i))[0] for i in (0, 1, 2, 95, 96, 97)], [1, 0, 0, 0, 1, 0])
        self.assertIn("told later: closed without a forecast: https://example.org/98/", self.go(**missed(98))[1])

    def test_a_problem_never_hides_a_worse_one(self):
        texts = ("Metaculus refused a forecast (error 400)", "Metaculus refused a forecast (error 403)")
        self.assertEqual([self.go(now=NOON + i * 900, alerts=[text])[0] for i, text in enumerate(texts)], [1, 1])

    def test_amounts_and_post_numbers_do_not_make_new_problems(self):
        for text, numbers in (("a question cannot be read: post {}", (45517, 46223)),
                              ("the AI models cost more than planned: ${:.2f} for 10 questions", (1.85, 2.4))):
            codes = [self.go(now=NOON + i * 900, alerts=[text.format(n)])[0] for i, n in enumerate(numbers)]
            self.assertEqual(codes, [1, 0], text)

    def test_only_several_failures_in_a_row_are_mailed(self):
        codes = [self.go(now=NOON + i * 900, code=code)[0] for i, code in enumerate((1, 1, 0, 1, 1, 1, 1))]
        self.assertEqual(codes, [0, 0, 0, 0, 0, 1, 0])

    def test_failures_whose_cause_is_told_are_not_mailed_twice(self):
        codes = [self.go(now=NOON + i * 900, code=1, alerts=["the key is refused"])[0] for i in range(6)]
        self.assertEqual(codes, [1, 0, 0, 0, 0, 0])

    def test_a_crash_is_a_failed_run_that_loses_nothing(self):
        self.go(state="before")
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            codes = [self.go(now=NOON + i * 900, crash=True)[0] for i in range(1, 5)]
        self.assertEqual(codes, [0, 0, 1, 0])
        self.assertEqual(self.calls[-1], ("run", "before"))
        self.assertIn("out of order", errors.getvalue())

    def test_reminds_the_owner_to_delete_the_job_after_the_season(self):
        for mode in ("run", "off", "check"):
            self.store.values.clear()
            self.assertEqual(self.go("off" if mode == "off" else "run", now=AFTER - 900)[0], 0)
            code, log = self.go(mode, now=AFTER)
            self.assertEqual((code, self.go(mode, now=AFTER + 900)[0]), (1, 0))
            self.assertIn("delete this cron job", log)
            self.assertNotIn("BOT_MODE", log)
        self.assertNotIn("off", [mode for mode, _ in self.calls])


class TheMemory(Case):
    def test_a_short_absence_is_not_noticed(self):
        self.go(state="first")
        self.store.refuse = 2
        code, log = self.go()
        self.assertEqual((code, self.calls[-1]), (0, ("run", "first")))
        self.assertIn("it answers", log)

    def test_without_it_the_bot_works_and_one_mail_a_day_is_sent(self):
        for nothing in (Memory(""), Memory("redis://red-abc:6379x"), Memory("redis://127.0.0.1:1", pause=0)):
            codes = [self.go(now=now, memory=nothing, alerts=["the key is refused"])[0]
                     for now in (NOON, MORNING, MORNING + 900)]
            self.assertEqual(codes, [0, 1, 0])
        self.assertEqual([mode for mode, _ in self.calls], ["run"] * 9)

    def test_what_could_not_be_read_is_never_replaced(self):
        self.go(state="precious")
        self.store.refuse = 3                              # absent at the start of the run, back at its end
        self.assertEqual(self.go(state="poor")[0], 0)
        self.go()
        self.assertEqual([state for _, state in self.calls], ["", "", "precious"])

    def test_a_memory_that_cannot_be_written_is_told_once_a_day(self):
        self.store.full = True
        codes = [self.go(now=now)[0] for now in (NOON, NOON + 900, MORNING, MORNING + 900)]
        self.assertEqual(codes, [0, 0, 1, 0])
        self.assertIn("cannot be written", self.go()[1])

    def test_a_restart_that_erases_everything_is_harmless(self):
        self.go(state="first")
        self.store.values.clear()
        self.assertEqual(self.go()[0], 0)
        self.assertEqual(self.calls[-1], ("run", ""))

    def test_unreadable_content_is_ignored(self):
        for content in (b"not json", b"[1, 2]", b'{"mailed": [1]}', b'{"mailed": {"x": "text"}}', b'{"failures": "a"}',
                        b'{"failures": Infinity}', b'{"state": 5}', b'{"state": "a\\u0000b"}'):
            self.store.values[b"bot"] = content
            self.assertEqual([self.go(code=1)[0], self.go()[0]], [0, 0], content)

    def test_a_mail_dated_in_the_future_silences_nothing(self):
        self.store.values[b"bot"] = b'{"mailed": {"the key is refused": Infinity}}'
        self.assertEqual(self.go(alerts=["the key is refused"])[0], 1)

    def test_an_answer_cut_short_is_an_error(self):
        with mock.patch.object(on_render.socket, "create_connection") as connect:
            answer = connect.return_value.__enter__.return_value.makefile.return_value.__enter__.return_value
            answer.readline.return_value, answer.read.return_value = b"$10\r\n", b"abc"
            with self.assertRaises(OSError):
                self.memory.ask("GET", "bot")


class TheModes(Case):
    def test_off_does_nothing_at_all(self):
        self.assertEqual(self.go("off")[0], 0)
        self.assertEqual(self.go("")[0], 0)
        self.assertEqual((self.calls, self.store.commands), ([], []))

    def test_an_unknown_mode_is_told(self):
        code, log = self.go("runn")
        self.assertEqual((code, self.calls), (1, []))
        self.assertIn("BOT_MODE must be one of: off, alarm, check, price, test, run", log)
        self.assertEqual(self.go("runn", now=NOON + 900)[0], 0)

    def test_the_alarm_can_be_tried_as_often_as_needed(self):
        for memory in (self.memory, self.memory, Memory("")):
            code, log = self.go("alarm", memory=memory)
            self.assertEqual((code, self.calls), (1, []))
            self.assertIn("TO THE OWNER: this is only a test of the alarm", log)

    def test_a_paid_mode_is_started_once_a_day_at_most(self):
        for paid in ("test", "price"):
            codes = [self.go(paid, now=BEFORE + i * 900, code=1)[0] for i in range(4)]
            self.assertEqual([mode for mode, _ in self.calls], [paid])
            self.assertEqual(codes, [1, 1, 0, 0])          # its failure is mailed, then the mode left on it
            self.calls.clear()

    def test_a_paid_mode_is_never_started_without_memory(self):
        for paid in ("test", "price"):
            self.store.full = False
            for memory in (Memory(""), self.memory):
                code, log = self.go(paid, now=MORNING, memory=memory)
                self.assertEqual((code, self.calls), (1, []))
                self.assertIn(f"Mode {paid} is not started", log)
                self.store.full = True                     # next: it answers, but keeps nothing

    def test_a_check_with_a_problem_never_looks_good(self):
        self.assertEqual([self.go("check", now=BEFORE + i, code=c)[0] for i, c in enumerate((0, 1, 1, 0))],
                         [0, 1, 1, 0])
        self.assertEqual(self.go("check", now=BEFORE, memory=Memory(""))[0], 1)
        self.store.full = True
        self.assertEqual(self.go("check", now=BEFORE)[0], 1)

    def test_a_mode_left_on_check_or_test_is_told(self):
        for mode, now, codes in (("check", BEFORE, [0, 0, 0]), ("test", BEFORE, [0, 1, 0]),
                                 ("check", NOON, [1, 0, 0]), ("test", NOON, [1, 0, 0]),
                                 ("price", BEFORE, [0, 1, 0]), ("price", NOON, [1, 0, 0])):
            self.store.values.clear()
            self.assertEqual([self.go(mode, now=now + i * 900)[0] for i in range(3)], codes, mode)
        self.assertIn("BOT_MODE is still test: no question", self.go("test")[1])

    def test_a_check_keeps_the_state_of_the_runs(self):
        self.go(state="kept")
        self.go("check")
        self.go()
        self.assertEqual(self.calls[-1], ("run", "kept"))

    def test_the_whole_program_names_the_missing_keys(self):
        env = {k: v for k, v in os.environ.items() if k not in ("METACULUS_TOKEN", "OPENROUTER_API_KEY")}
        env.update(BOT_MODE=" Check ", MEMORY_URL=self.store.url, PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, str(HERE / "on_render.py")], env=env, text=True, timeout=30,
                              capture_output=True)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("missing secret: METACULUS_TOKEN, OPENROUTER_API_KEY", done.stdout)
        self.assertIn("TO THE OWNER: the check found a problem", done.stdout)
        self.assertIn("the check found a problem", json.loads(self.store.values[b"bot"])["mailed"])


if __name__ == "__main__":
    unittest.main()
