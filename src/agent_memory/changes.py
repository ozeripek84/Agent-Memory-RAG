"""Does a new sentence replace an older one about the same thing?

What changes is a state: "I have 500 followers" and later "600 followers". What happened does not change, it adds up:
"I sold 20 plants" and later "I sold 12 bunches" are both true. So two sentences are compared by what they count, and
dates do not count as numbers.
"""

import re

from .clock import DAYS, MONTHS, WORDS, number

COUNT = r"(\d+(?:\.\d+)?|(?<!new )(?<!the )(?<!old )(?<!this )(?<!that )one|" + "|".join(WORDS[2:]) + ")"
EVERY = r"(?:a|an|per|every|each)"
TIME = r"(day|night|week|month|year)s?"
DATE = re.compile(
    rf"\b(?:{'|'.join(MONTHS)}) \d{{1,2}}(?:st|nd|rd|th)?\b|\b\d{{1,2}}(?:st|nd|rd|th)\b|\b(?:19|20)\d\d\b|\b\d+/\d+\b"
    rf"|\b{COUNT} {TIME} ago\b|\b(?:last|past|next) {COUNT} {TIME}"
)
VAGUE = set(
    re.findall(r"\w+", "so far different ones of them already now in and total times time or more at for that to")
)
CHANGED = re.compile(
    r"\b(?:now|no longer|anymore|instead|again|switched|changed|moved|updated|not \w+ any more)\b", re.I
)
NAMED = re.compile(r"(?<=[a-z,] )(?!I'|I\b)[A-Z][\w&-]+")
NOT_NAMES = {word.capitalize() for word in (*MONTHS, *DAYS)}
VALUE = re.compile(r"\$?\d[\d,.:/%-]*|\b(?:" + "|".join(WORDS) + r"|once|twice)\b", re.I)

Amount = tuple[str, str]  # how many, of what


def names(text: str) -> set[str]:
    return set(NAMED.findall(text)) - NOT_NAMES


def values(text: str) -> set[str]:
    return {value.lower().rstrip(".,:-") for value in VALUE.findall(text)}


def amounts(text: str) -> set[Amount]:
    """ "yoga twice a week, three bikes" -> {("2", "a week"), ("3", "bike")}"""
    text = DATE.sub(" ", re.sub(r"(?<=\d),(?=\d{3})", "", text.lower()))
    found: set[Amount] = set()

    def take(pattern: str, amount) -> None:
        nonlocal text
        found.update(amount(m) for m in re.finditer(pattern, text))
        text = re.sub(pattern, " ", text)

    def count(word: str) -> str:
        return word if word[0].isdigit() else str(number(word))

    take(r"\$(\d+(?:\.\d+)?)", lambda m: (m[1], "$"))
    take(r"\b(\d+:\d\d)\b", lambda m: (m[1], "clock"))
    take(r"\b(\d+-\d+)\b(?! ?(?:min|hour|day|week|month|year))", lambda m: (m[1], "score"))
    take(rf"\b(?:about )?{COUNT} (hour|minute|mile|page)s? {EVERY} {TIME}", lambda m: (count(m[1]), f"{m[2]} a {m[3]}"))
    take(rf"\ban hour {EVERY} {TIME}", lambda m: ("1", f"hour a {m[1]}"))
    take(rf"\b{COUNT} times {EVERY} {TIME}", lambda m: (count(m[1]), f"a {m[2]}"))
    take(rf"\b(once|twice) {EVERY} {TIME}", lambda m: ("1" if m[1] == "once" else "2", f"a {m[2]}"))
    take(rf"\bevery (?:{COUNT}|(other)) {TIME}", lambda m: (f"1/{count(m[1]) if m[1] else 2}", f"a {m[3]}"))
    take(rf"\b(?:every|each) {TIME}", lambda m: ("1", f"a {m[1]}"))
    take(r"\b(dai|week|month|year)ly\b", lambda m: ("1", f"a {m[1].replace('dai', 'day')}"))
    for m in re.finditer(rf"\b{COUNT}[ -]+([a-z]+)?", text):
        unit = m[2] or ""
        found.add((count(m[1]), "" if unit in VAGUE else unit.removesuffix("s")))
    return found


def comparable(one: str, other: str) -> bool:
    """ "I have tried four so far" can be about any things, but not about money or a time."""
    return one == other or (
        "" in (one, other) and not {one, other} & {"$", "clock", "score"} and " " not in one + other
    )


def says_something_else(new: str, old: str) -> bool:
    same_name = names(new) & names(old)
    pairs = [
        (one, other)
        for one, unit in amounts(old)
        for other, unit_now in amounts(new)
        if comparable(unit, unit_now) and (unit != "$" or same_name)  # two prices are usually two things
    ]
    if pairs:
        return all(one != other for one, other in pairs)
    return bool(CHANGED.search(new)) and bool(names(old)) and names(new) != names(old)
