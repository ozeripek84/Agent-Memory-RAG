from datetime import datetime

import pytest
from grade import accepted, gradable, grade, says

from agent_memory.data import Question


def asked(text: str, expected: str, name: str = "q", kind: str = "multi-session") -> Question:
    return Question(name, kind, text, datetime(2023, 5, 1), expected, [])


FIRST = "Which device did I get first, the Samsung Galaxy S22 or the Dell XPS 13?"
CASES = [
    ("How many bikes do I own?", "4", "Four bikes", "right"),
    ("How many bikes do I own?", "4", "5", "wrong"),
    ("How many bikes do I own?", "4", "3 or 4", "wrong"),  # not an answer
    ("How many followers do I have?", "1,250", "1250 followers", "right"),
    ("What was my time?", "25 minutes and 50 seconds (or 25:50)", "25:50", "right"),
    ("What was my time?", "25 minutes and 50 seconds (or 25:50)", "26:30", "wrong"),
    ("How many days ago?", "9 days ago. 10 days (including the last day) is also acceptable.", "10 days", "right"),
    ("How many days ago?", "9 days ago. 10 days (including the last day) is also acceptable.", "11 days", "wrong"),
    ("How many months ago did I move?", "Five months ago", "5 weeks ago", "wrong"),
    ("How often do I see Dr. Smith?", "every week", "weekly", "right"),
    ("How often do I see Dr. Smith?", "every week", "every two weeks", "wrong"),
    ("How often do I go?", "Three times a week.", "3 times per week", "right"),
    ("What was I pre-approved for?", "$400,000", "$400,000 from Wells Fargo", "right"),
    ("What was I pre-approved for?", "$400,000", "$350,000", "wrong"),
    (FIRST, "Samsung Galaxy S22", "The Samsung Galaxy S22", "right"),
    (FIRST, "Samsung Galaxy S22", "Dell XPS 13", "wrong"),
    ("Which vehicle did I take care of first, the bike or the car?", "bike", "The car", "wrong"),
    ("What color was the scaly body of the Plesiosaur?", "The Plesiosaur had a blue scaly body.", "blue", "right"),
    (
        "What color was the scaly body of the Plesiosaur?",
        "The Plesiosaur had a blue scaly body.",
        "The Plesiosaur was green",
        "wrong",
    ),
    ("Where did Rachel move to?", "the suburbs", "Chicago", "wrong"),
    ("Where did Rachel move to?", "the suburbs", "to the suburbs", "right"),
    ("What did I do in the garden?", "planting 12 new tomato saplings", "planted 12 tomato saplings", "right"),
]


@pytest.mark.parametrize("question, expected, answer, verdict", CASES)
def test_grade(question, expected, answer, verdict):
    assert grade(asked(question, expected), True, answer) == verdict


def test_not_known_and_invented():
    assert grade(asked("How many?", "4"), False, "") == "not known"
    assert grade(asked("How many?", "You did not say.", "q_abs"), False, "") == "right"
    assert grade(asked("How many?", "You did not say.", "q_abs"), True, "7") == "invented"


def test_what_code_cannot_grade():
    assert not gradable(asked("Any hotel?", "One with a view", kind="single-session-preference"))
    assert not gradable(asked("In which order?", " then ".join(["the concert"] * 9)))
    assert gradable(asked("How many?", "4")) and gradable(asked("How many?", "word " * 40, "q_abs"))
    assert accepted("5 days. 6 days (including the last day) is also acceptable.") == ["5 days", "6 days"]


def test_a_note_that_says_the_answer():
    followers = asked("How many Instagram followers do I have?", "600")
    assert says("On May 3 I reached 600 followers on Instagram.", followers)
    assert not says("I have 500 followers on Instagram.", followers) and not says("I paid $600 for a lamp.", followers)
    moved = asked("Where did Rachel move to?", "the suburbs")
    assert says("Rachel moved back to the suburbs again.", moved) and not says("Rachel moved to Chicago.", moved)
    long = "You could plan your followers. " * 12 + "1. Instagram has 600 filters. 2. Ask your followers."
    assert not says(long, followers) and says(long + " You reached 600 followers on Instagram!", followers)
