"""Decide how much a question may cost, from the money and the season that are left.

The spending limit carried by the OpenRouter key is the only record of what has been spent.
"""
from __future__ import annotations

from datetime import datetime

from . import config
from .config import Tier


def questions_to_come(now: datetime) -> float:
    """Season questions still expected, assuming they are spread evenly."""
    start, end = config.SEASON.first_day, config.SEASON.last_day
    left = (end - max(now, start)) / (end - start)
    return max(8.0, config.SEASON_QUESTIONS * min(1.0, max(0.0, left)))


def practice_money(remaining: float, used: float) -> float:
    return min(config.PRACTICE_CAP_USD - used, remaining)


def choose_tier(now: datetime, remaining: float, used: float, practice: bool) -> Tier | None:
    """The best tier that leaves enough for the rest of the season; None = do not forecast."""
    if remaining < config.STOP_BELOW_USD:
        return None
    if practice:
        # The practice round has its own ceiling and must never eat into the season. The first half of
        # its money measures the tier the season will use most, the rest covers more questions.
        left = practice_money(remaining, used)
        if left > config.PRACTICE_CAP_USD / 2:
            return config.ECONOMY
        return config.MINIMAL if config.MINIMAL.expected_cost <= left else None
    per_question = remaining / questions_to_come(now)
    for tier in config.TIERS:
        if tier.expected_cost <= per_question * 1.03:
            return tier
    # Short of money: the cheapest tier while it lasts.
    return config.MINIMAL if remaining >= config.MINIMAL.expected_cost else None
