"""Every setting of the bot in one place. Nothing secret belongs in this file."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Tournament:
    slug: str
    first_day: datetime
    last_day: datetime


# The season is what the budget is for. The practice round only runs before the season starts.
SEASON = Tournament("spring-futureeval-2027", _utc(2027, 1, 25), _utc(2027, 5, 3))
PRACTICE = Tournament("minibench", _utc(2027, 1, 11), _utc(2027, 1, 25))
TEST_AREA = "bot-testing-area"            # unscored questions of every type
SEASON_QUESTIONS = 330                    # announced: 300 to 350


# ---------------------------------------------------------------- money
SEASON_CAP_USD = 50.0                     # the spending limit the key must carry, at most
PRACTICE_CAP_USD = 6.0                    # most that the practice round may use
STOP_BELOW_USD = 0.10                     # below this, stop instead of failing half-way
TRIAL_NEEDS_USD = 1.0                     # the "test" mode uses the full tier on four questions
QUESTION_CAP_USD = 0.45                   # no new research for a question beyond this
UNPRICED_USD = 0.05                       # counted for research cut before its price arrived


@dataclass(frozen=True)
class Forecaster:
    """A model that does its own research, then forecasts."""

    model: str
    weight: float
    effort: str
    max_tokens: int
    engine: str                           # search index; a different one for each member
    searches: int
    pages: int
    max_cost: float                       # dollars after which the model must stop searching
    flex: bool = False                    # try the half-price, lower-priority service first
    fallback: str | None = None           # model to try if this one is unavailable
    provider: dict | None = None          # which hosts may serve the model
    fallback_provider: dict | None = None


@dataclass(frozen=True)
class Tier:
    name: str
    expected_cost: float                  # dollars per question, searches included
    forecasters: tuple[Forecaster, ...]


# Why models that search for themselves: in the autumn 2026 tournament the same models scored 12 to
# 20 points per question that way, against -8 to +3 when they were only given a ready-made brief.
_HELIUM = Forecaster("google/gemini-helium", 2.0, "high", 16000, "perplexity", 4, 4, 0.09,
                     flex=True, fallback="google/gemini-4-hydrogen")
# Open models are served by many hosts, some with coarse rounding: accept 8-bit hosts only.
_EIGHT_BITS = {"quantizations": ["fp8"]}
_KIMI = Forecaster("moonshotai/kimi-k3.2-flash", 1.0, "high", 16000, "parallel", 3, 3, 0.05,
                   fallback="z-ai/glm-5.3", fallback_provider=_EIGHT_BITS)
_DEEPSEEK = Forecaster("deepseek/deepseek-v4.1-flash-1214", 1.0, "high", 16000, "exa", 3, 3, 0.05,
                       provider=_EIGHT_BITS)

FULL = Tier("full", 0.17, (_HELIUM, _KIMI, _DEEPSEEK))
ECONOMY = Tier("economy", 0.135, (_HELIUM, _KIMI))
MINIMAL = Tier("minimal", 0.07, (_KIMI, _DEEPSEEK))
TIERS = (FULL, ECONOMY, MINIMAL)          # from best to cheapest

LAST_RESORT = "moonshotai/kimi-k3.2-flash"  # one plain forecast when every other call has failed
SMALL_MODEL = "openai/gpt-6-luna"         # keywords, and repairing an unreadable answer


# ---------------------------------------------------------------- limits
QUESTIONS_AT_ONCE = 5
SOURCES_SECONDS = 4 * 60                  # longest wait for the free sources
QUESTION_SECONDS = 24 * 60                # longest time spent on one question
FLEX_SECONDS = 15 * 60                    # the half-price service may take up to 15 minutes
MODEL_CALL_SECONDS = 600                  # a call cut short is often still paid for: be patient
SILENCE_SECONDS = 120                     # nothing at all received for this long: give up
MIN_SECONDS_LEFT = 60                     # closer to the deadline, give up
HURRY_SECONDS = 26 * 60                   # closer than this, forecast without any research
POST_SECONDS = 25 * 60                    # how long to insist when Metaculus is down
JOB_SECONDS = 80 * 60                     # the workflow stops a run after 90 minutes
RUN_SECONDS = 40 * 60                     # after this, leave the remaining questions to the next run
PAID_TRIES = 2                            # a question that failed this many times is not paid for again
OUTAGE_RUNS = 3                           # runs in a row without Metaculus or OpenRouter before an alert
WEAK_QUESTIONS = 6                        # questions in a row without the main model before an alert
BARE_QUESTIONS = 3                        # questions in a row without any web search before an alert
BINARY_RANGE = (0.02, 0.98)
OPTION_FLOOR = 0.01                       # smaller when a question has more than six options
OPEN_TAIL = 0.01                          # smallest probability beyond each open bound
LIST_VALUES_UP_TO = 40                    # discrete questions: ask for each value up to this many
