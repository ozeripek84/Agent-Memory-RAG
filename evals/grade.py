"""Is an answer right? Decided by code, without a second model.

Numbers must be the same numbers with the same unit of time. Names and phrases must contain most of the words of the
expected answer that the question does not already contain. Answers that need a judgement (advice that fits somebody's
taste, long lists) are not graded at all: `gradable` leaves them out, and the README says how many.
"""

import re

from agent_memory.data import Question

COUNT = re.findall(r"\w+", "zero one two three four five six seven eight nine ten eleven twelve")
NUMBERS = {word: n for n, word in enumerate(COUNT)}
NUMBERS |= {"once": 1, "twice": 2, "thrice": 3, "half": 0.5}
UNITS = {"second", "minute", "hour", "day", "night", "week", "weekend", "month", "year"}
EVERY = {"daily": "1 day", "weekly": "1 week", "monthly": "1 month", "yearly": "1 year"}
SMALL = set(
    re.findall(
        r"\w+",
        "a an the of to in on at for from by with and or is are was were be been i you my your me it its this that "
        "these those there they them he she his her their our we did do does have has had not no about around "
        "approximately roughly total also acceptable ago since each per times time user way "
        "what which who where when why how many much often",
    )
)
LONG = 14  # words: a longer expected answer is a list or an explanation


def plain(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower().replace("’", "'"))
    text = re.sub(r"\b(?:every|each) (?=(?:day|week|month|year)\b)", "1 ", text)
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b|\bas of [^.,;]*", " ", text)  # the date of a note is not the answer
    text = re.sub(r"'s\b", "", text)
    return re.sub(r"\b(?:" + "|".join(EVERY) + r")\b", lambda m: EVERY[m[0]], text)


def tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", plain(text))


def number(word: str) -> float | None:
    if word in NUMBERS:
        return float(NUMBERS[word])
    return float(word) if word[0].isdigit() else None


def stem(word: str) -> str:
    return re.sub(r"^(\w{3,}?)(?:ings?|ed|es|s|e)$", r"\1", word)


def numbers(text: str) -> set[float]:
    return {n for word in tokens(text) if (n := number(word)) is not None}


def units(text: str) -> set[str]:
    return {word.removesuffix("s") for word in tokens(text)} & UNITS


def words(text: str) -> set[str]:
    kept = (w for w in tokens(text) if w not in SMALL and number(w) is None and w.removesuffix("s") not in UNITS)
    return {stem(word) for word in kept}


def accepted(expected: str) -> list[str]:
    """ "5 days. 6 days (including the last day) is also acceptable." and "25 minutes and 50 seconds (or 25:50)" """
    first, _, second = expected.partition(" (or ")
    parts = [first, second.rstrip(").")] if second else re.split(r"(?<=[a-z])\. (?=\d+ \w+ \(including)", expected)
    return [re.sub(r"\(including.*", "", part).strip() for part in parts]


def gradable(q: Question) -> bool:
    return not q.answerable or (q.kind != "single-session-preference" and len(tokens(q.answer)) <= LONG)


def matches(answer: str, expected: str, question: str) -> bool:
    asked = words(question)
    wanted = words(expected) - asked or words(expected)
    if numbers(expected) and not wanted:
        same_unit = not (units(expected) and units(answer)) or bool(units(expected) & units(answer))
        return numbers(answer) == numbers(expected) and same_unit
    if not wanted:
        return plain(expected).strip(" .") in plain(answer)
    return len(wanted & words(answer)) / len(wanted) >= 0.5


def says(text: str, q: Question) -> bool:
    """Does a note contain the expected answer? Unlike an answer it may hold other numbers, but it has to be about the
    question: a "4" alone says nothing. In a long text one sentence has to say it, not words from here and there."""
    if len(text) > 300:
        return any(says(sentence, q) for sentence in re.split(r"(?<=[.!?:])\s+|\n+", text) if len(sentence) <= 300)
    about = words(q.text)
    if len(about & words(text)) < min(2, len(about)):
        return False
    for expected in accepted(q.answer):
        wanted = words(expected) - about
        if numbers(expected) <= numbers(text) and len(wanted & words(text)) >= len(wanted) / 2:
            return True
    return False


def grade(q: Question, known: bool, answer: str) -> str:
    """right | wrong | not known; for a question without an answer: right (it said so) | invented"""
    if not q.answerable:
        return "invented" if known else "right"
    if not known:
        return "not known"
    return "right" if any(matches(answer, one, q.text) for one in accepted(q.answer)) else "wrong"
