"""One question from start to finish: free sources, independent forecasts, average."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import answers, config, prompts, sources
from .answers import BadAnswer, Opinion
from .config import Forecaster, Tier
from .llm import BadKey, ModelError, OpenRouter, OutOfMoney, Reply, fetch_tool, search_tool
from .metaculus import Question


@dataclass
class Result:
    forecast: object
    comment: str
    short_comment: str
    cost: float
    models: list[str]                      # who answered, how, and for how much
    asked: int
    searches: int
    weak: bool                             # the main model of the tier did not answer
    bare: bool                             # research was planned, but nobody could search
    queue: bool | None                     # the half-price queue: gave the answer, wasted time or money, or neither
    problems: list[str] = field(default_factory=list)


class Purse:
    """What one question has used so far; refuses new research beyond its money or its time."""

    def __init__(self, llm: OpenRouter, seconds: float, may_queue: bool) -> None:
        self.llm = llm
        self.until = time.monotonic() + seconds
        self.may_queue = may_queue          # is it reasonable to ask the half-price queue?
        self.queue: bool | None = None      # what it did (see Result)
        self.cost = 0.0
        self.searches = 0
        self._lock = threading.Lock()

    def left(self) -> float:
        return self.until - time.monotonic()

    def ask(self, model: str, prompt: str, seconds: float | None = None, worth: float = 0.0, **options) -> Reply:
        """`worth`: dollars to count for each call that is cut, and probably billed, before its price arrives."""
        # The ceiling stops research only: a plain call costs little and can still save the question.
        if options.get("tools") and self.cost >= config.QUESTION_CAP_USD:
            raise ModelError("ceiling of this question reached")
        seconds = min(seconds or config.MODEL_CALL_SECONDS, self.left())
        if seconds < 1:
            raise ModelError("time of this question used up")
        try:
            reply = self.llm.ask(model, prompt, seconds=seconds, **options)
        except ModelError as error:
            self._count(error, worth)
            raise
        self._count(reply, worth)
        with self._lock:
            self.searches += reply.searches
        return reply

    def _count(self, call: Reply | ModelError, worth: float) -> None:
        with self._lock:
            self.cost += call.cost + worth * call.unpriced


def said(error: Exception) -> str:
    """What the public log may show: our own messages in full, only the type of an unexpected error."""
    if isinstance(error, (ModelError, BadAnswer, OutOfMoney, BadKey)):
        return str(error)
    return f"unexpected {type(error).__name__}"


def free_sources(q: Question, purse: Purse, reader, problems: list[str]) -> str:
    """Pages cited by the question and play-money markets. A failure here never stops the question."""

    def markets() -> list[str]:
        reply = purse.ask(config.SMALL_MODEL, prompts.keywords(q), max_tokens=1000, effort="low",
                          json_only=True, seconds=60)
        queries = answers.last_json(reply.text, "queries").get("queries")
        return sources.manifold([str(t) for t in queries] if isinstance(queries, list) else [], reader)

    def pages() -> list[tuple[str, str]]:
        urls = sources.links(q.criteria, q.fine_print, q.background)
        found = sources.cited_pages(urls, reader=reader)
        if urls and not found:
            problems.append("none of the cited pages could be read")
        return found

    pool = ThreadPoolExecutor(2)            # not "with": it would wait for a page that never ends
    jobs = pool.submit(pages), pool.submit(markets)
    pool.shutdown(wait=False)
    until = time.monotonic() + config.SOURCES_SECONDS
    found: list[list] = []
    for name, job in zip(("cited pages", "markets"), jobs):
        try:
            found.append(job.result(max(0.0, until - time.monotonic())))
        except (OutOfMoney, BadKey):
            raise
        except Exception as error:          # these sources are only a help
            problems.append(f"{name}: {said(error)}")
            found.append([])
    text = prompts.context(*found)
    return text if len(text) <= 24000 else text[:24000] + "\n(cut)"


def opinion(q: Question, purse: Purse, member: Forecaster, extra: str, now: datetime,
            research: bool) -> tuple[Opinion, bool, list[str]]:
    """One model researches and forecasts; if it is unavailable, its substitute does.

    Returns the opinion, whether it comes from the chosen model, and what went wrong before.
    """
    options: dict = {"max_tokens": member.max_tokens, "effort": member.effort}
    worth = member.max_cost if research else 0.0
    if research:
        prompt = prompts.forecast(q, now, extra, member.searches, member.pages)
        options["tools"] = [search_tool(member.engine, member.searches), fetch_tool(member.pages)]
        options["stop_tools_when"] = [
            {"type": "step_count_is", "step_count": member.searches + member.pages + 1},
            {"type": "max_cost", "max_cost_in_dollars": member.max_cost}]
    else:
        prompt = prompts.forecast(q, now, extra)
    ways: list[tuple[str, str, dict]] = []  # model, remark for the log, options
    if member.half_price and research and purse.may_queue:
        ways.append((member.model, " (half price first)",
                     {"provider": member.half_price, "seconds": config.QUEUE_SECONDS,
                      "silence": config.QUEUE_SECONDS}))
    ways.append((member.model, "", {"provider": member.provider}))
    if member.fallback:
        ways.append((member.fallback, "", {"provider": member.fallback_provider}))
    notes: list[str] = []
    bought = 0                              # in the queue, without a usable answer
    for model, remark, more in ways:
        name = model.split("/")[-1] + remark
        start, reply = time.monotonic(), None
        try:
            reply = purse.ask(model, prompt, buys=1 if remark else 2 - bought, worth=worth, **options, **more)
            answer = _read(q, purse, reply)
        except (ModelError, BadAnswer) as error:
            lost = reply.cost if reply else error.cost + worth * error.unpriced
            notes.append(f"{name}: {error}" + (f" (about ${lost:.2f} lost)" if lost > 0.01 else ""))
            # Research that is, or may be, paid for is bought twice at most: in the queue and then, whatever
            # went wrong there, at full price; or twice at full price. No substitute after that.
            if reply or research and lost > 0.01:
                if not remark:
                    break
                bought = 1
            if remark and (bought or time.monotonic() - start > config.QUEUE_SECONDS / 2):
                purse.queue = False         # a refusal at once is no waste
            continue
        if remark:
            purse.queue = True
        if worth * reply.unpriced > 0.01:
            notes.append(f"{name}: a first answer was cut (about ${worth * reply.unpriced:.2f} lost)")
        return Opinion(name, member.weight, answer, reply.text, reply.cost), model == member.model, notes
    raise ModelError(" | ".join(notes))


def _read(q: Question, purse: Purse, reply: Reply):
    try:
        return answers.read(q, reply.text)
    except BadAnswer as first:
        # The research is paid for: have a small model copy the forecast into the right format.
        fixed = purse.ask(config.SMALL_MODEL, prompts.repair(q, reply.text), max_tokens=3000,
                          effort="low", json_only=True, seconds=120)
        try:
            return answers.read(q, fixed.text, strict=False)
        except BadAnswer:
            raise first from None


def work(q: Question, llm: OpenRouter, tier: Tier, queue: bool, reader=sources.read, clock=None) -> Result:
    clock = clock or (lambda: datetime.now(timezone.utc))
    left = q.seconds_left(clock())
    total = min(config.QUESTION_SECONDS, left - 30)
    purse = Purse(llm, total * 5 / 6, queue)       # the last sixth is kept for the last resort
    try:
        return _work(q, purse, tier, reader, clock(), left > config.HURRY_SECONDS, total)
    except ModelError as error:
        error.cost = purse.cost            # so that the caller knows what this failure cost
        raise


def _work(q: Question, purse: Purse, tier: Tier, reader, now: datetime, research: bool,
          total: float) -> Result:
    problems: list[str] = []
    extra = free_sources(q, purse, reader, problems) if research else ""
    if not research:
        problems.append("deadline close: no research")

    opinions: list[Opinion] = []
    weak = True
    stop: Exception | None = None
    with ThreadPoolExecutor(len(tier.forecasters)) as pool:
        jobs = [pool.submit(opinion, q, purse, m, extra, now, research) for m in tier.forecasters]
        for member, job in zip(tier.forecasters, jobs):
            try:
                found, own, notes = job.result()
            except (OutOfMoney, BadKey) as error:
                stop = error
                problems.append(said(error))
            except Exception as error:      # one failing model must not take the others down
                problems.append(said(error))
            else:
                opinions.append(found)
                problems += notes
                if member is tier.forecasters[0] and own:
                    weak = False
    if not opinions and stop is None:
        # Last resort: one forecast without tools.
        purse.until += total / 6
        name = config.LAST_RESORT.split("/")[-1] + " (last resort)"
        try:
            reply = purse.ask(config.LAST_RESORT, prompts.forecast(q, now, extra), max_tokens=16000,
                              effort="high")
            opinions.append(Opinion(name, 1.0, _read(q, purse, reply), reply.text, reply.cost))
        except (ModelError, BadAnswer) as error:
            problems.append(f"{name}: {error}")
    if not opinions:
        raise stop or ModelError("no model gave a usable forecast: " + " | ".join(problems))
    forecast = answers.combine(q, [(o.answer, o.weight) for o in opinions])
    return Result(forecast, answers.comment(q, forecast, opinions, tier.name), answers.headline(q, forecast),
                  purse.cost, [f"{o.model} ${o.cost:.3f}" for o in opinions], len(tier.forecasters), purse.searches,
                  weak, research and purse.searches == 0, purse.queue, problems)
