from datetime import date

import pytest

from agent_memory.clock import about_time, period

AT = date(2023, 5, 24)  # a Wednesday


@pytest.mark.parametrize(
    "text, first, last",
    [
        ("I got my car serviced on March 15th", "2023-03-15", "2023-03-15"),
        ("an issue with the GPS on 3/22", "2023-03-22", "2023-03-22"),
        ("since December 24", "2022-12-24", "2022-12-24"),  # the last one, not the next one
        ("the workshop last Saturday", "2023-05-20", "2023-05-20"),
        ("we met last Wednesday", "2023-05-17", "2023-05-17"),
        ("I wore them yesterday", "2023-05-23", "2023-05-23"),
        ("what did I do two weeks ago?", "2023-05-07", "2023-05-13"),
        ("three days ago", "2023-05-21", "2023-05-21"),
        ("in the past two months", "2023-03-25", "2023-05-24"),
        ("the last 10 days", "2023-05-14", "2023-05-24"),
        ("in early April", "2023-04-01", "2023-04-11"),
        ("in February", "2023-02-01", "2023-03-03"),
        ("this month", "2023-05-01", "2023-05-24"),
        ("this year", "2023-01-01", "2023-05-24"),
        ("I planted them today", "2023-05-24", "2023-05-24"),
    ],
)
def test_periods(text, first, last):
    assert period(text, AT) == (date.fromisoformat(first), date.fromisoformat(last))


@pytest.mark.parametrize(
    "text", ["my 1/72 scale bomber", "I may go", "I have a cat", "on February 30", "a 1/48 scale kit"]
)
def test_no_period(text):
    assert period(text, AT) is None


def test_questions_about_time():
    assert about_time("Which did I buy first, the phone or the laptop?") and about_time("How many days ago did I move?")
    assert not about_time("How many bikes do I own?") and not about_time("Where do I live?")
