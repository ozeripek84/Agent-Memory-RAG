"""Dates in plain words, resolved by code: "two weeks ago", "last Saturday", "in early April", "on 3/22"."""

import calendar
import re
from datetime import date, timedelta

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
NUMBERS = {word: n for n, word in enumerate(WORDS)} | {"a": 1, "an": 1, "couple of": 2, "few": 3}
MONTHS = [month.lower() for month in calendar.month_name[1:]]
DAYS = [day.lower() for day in calendar.day_name]
N = r"(\d+|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + r")"
MONTH = "(" + "|".join(MONTHS) + ")"
UNIT = {"day": 1, "week": 7, "month": 30, "year": 365}


def number(word: str) -> int:
    return int(word) if word.isdigit() else NUMBERS[word]


def latest(at: date, month: int, day: int) -> date | None:
    """The last time this day of the year came by."""
    for year in (at.year, at.year - 1):
        try:
            found = date(year, month, day)
        except ValueError:
            return None
        if found <= at:
            return found
    return None


def period(text: str, at: date) -> tuple[date, date] | None:
    """The stretch of time a text talks about, seen from the day it was said. None if it names none."""
    text = text.lower()
    if found := re.search(rf"\b{MONTH} (\d{{1,2}})(?:st|nd|rd|th)?\b", text):
        day = latest(at, MONTHS.index(found[1]) + 1, int(found[2]))
        return (day, day) if day else None
    if found := re.search(r"\b(1[0-2]|[1-9])/([12]\d|3[01]|[1-9])\b(?!/| scale)", text):
        day = latest(at, int(found[1]), int(found[2]))
        return (day, day) if day else None
    if found := re.search(rf"\b(?:past|last) {N} (day|week|month|year)s\b", text):
        return at - timedelta(number(found[1]) * UNIT[found[2]]), at
    if found := re.search(rf"\b{N} (day|week|month|year)s? ago\b", text):
        middle, unit = at - timedelta(number(found[1]) * UNIT[found[2]]), UNIT[found[2]]
        slack = timedelta({1: 0, 7: 3, 30: 15, 365: 180}[unit])
        return middle - slack, min(middle + slack, at)
    if found := re.search(rf"\blast ({'|'.join(DAYS)})\b", text):
        back = (at.weekday() - DAYS.index(found[1])) % 7 or 7
        return at - timedelta(back), at - timedelta(back)
    if re.search(r"\byesterday\b|\blast night\b", text):
        return at - timedelta(1), at - timedelta(1)
    if re.search(r"\blast weekend\b", text):
        saturday = at - timedelta((at.weekday() - 5) % 7 or 7)
        return saturday, saturday + timedelta(1)
    if found := re.search(r"\b(last|past|previous) (week|month|year)\b", text):
        return at - timedelta(UNIT[found[2]] * (2 if found[1] == "last" and found[2] == "week" else 1)), at
    if re.search(r"\bthis (?:week|weekend)\b", text):
        return at - timedelta(at.weekday()), at
    if re.search(r"\bthis month\b", text):
        return at.replace(day=1), at
    if re.search(r"\bthis year\b", text):
        return date(at.year, 1, 1), at
    if found := re.search(rf"\b(?:(early|mid|late)[- ]|in |last |since )+{MONTH}\b", text):
        first = latest(at, MONTHS.index(found[2]) + 1, 1)
        part = re.search(rf"(early|mid|late)[- ]{MONTH}", text)
        low, high = {"early": (0, 10), "mid": (10, 20), "late": (19, 30)}.get(part[1] if part else "", (0, 30))
        return first + timedelta(low), min(first + timedelta(high), at)
    if re.search(r"\btoday\b|\btonight\b|\bthis (?:morning|afternoon|evening)\b", text):
        return at, at
    return None


def about_time(question: str) -> bool:
    """Does the question ask for an order, a date or a stretch of time, and so also about what is no longer true?"""
    return bool(
        re.search(
            r"\b(first|earliest|latest|order|before|after|since|when|ago|passed|between|previous(?:ly)?|used to|"
            r"originally|initially|how long|how many (?:days|weeks|months|years))\b",
            question.lower(),
        )
    )
