"""The tests have their own calendar.

Render runs them before every deployment. A name or a date corrected in config.py during the season must not make
them fail: the old version would keep running. The real calendar is checked by `test_parts.Calendar`.
"""
from datetime import datetime, timezone

from forecaster import config


def day(month: int, number: int) -> datetime:
    return datetime(2027, month, number, tzinfo=timezone.utc)


REAL = config.SEASON, config.PRACTICE
config.SEASON = config.Tournament("the-season", day(1, 25), day(5, 3))
config.PRACTICE = config.Tournament("the-practice-round", day(1, 11), day(1, 25))
