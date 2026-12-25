"""Five ways to put something from the past in front of the model. Same model, same room for text, same form."""

from datetime import datetime

from . import clock, config
from .store import Memory, Note, tokens

WAYS = {
    "none": "no memory",
    "recent": "the latest messages",
    "search": "search in all old messages",
    "facts": "search in extracted facts, replaced ones left out",
    "timed": "the same, and the dates in the question count",
}


def ranked(memory: Memory, user: str, question: str, at: datetime, way: str) -> list[Note]:
    """The records this way considers, the most promising first."""
    match way:
        case "none":
            return []
        case "recent":
            return memory.records(user, kind="message")[::-1]
        case "search":
            return memory.search(user, question, "message")
        case "facts":
            return memory.search(user, question, "fact", valid=True)
        case "timed":
            # What is no longer true matters for "what did I do first?", and misleads for "where do I live?".
            valid = None if clock.about_time(question) else True
            return memory.search(user, question, "fact", valid=valid, window=clock.period(question, at.date()))
    raise ValueError(f"{way!r} is not one of {', '.join(WAYS)}")


def notes(memory: Memory, user: str, question: str, at: datetime, way: str, room: int | None = None) -> list[Note]:
    """What the model gets to read, in the order it reads it."""
    return arranged(ranked(memory, user, question, at, way), way, at, room or config.CONTEXT_TOKENS)


def arranged(found: list[Note], way: str, at: datetime, room: int) -> list[Note]:
    if way == "timed":
        return sorted(fill(found, room, at), key=lambda n: (n.at, n.id))
    return fill(found, room)[:: -1 if way == "recent" else 1]


def fill(found: list[Note], room: int, at: datetime | None = None) -> list[Note]:
    chosen, seen = [], set()
    for n in found:
        size = tokens(line(n, at) + "\n")  # as the model will see it, dates included
        if n.text not in seen and size <= room:
            chosen.append(n)
            seen.add(n.text)
            room -= size
    return chosen


def line(n: Note, at: datetime | None = None) -> str:
    """One record as text. With `at`, code also says how long ago it was: small models are bad at counting days."""
    parts = [f"{n.at:%Y-%m-%d}"]
    if at and n.about:
        first, last = n.about
        parts.append(f"about {first}" if first == last else f"about {first} to {last}")
    if at:
        day = n.about[0] if n.about and n.about[0] == n.about[1] else n.at.date()
        parts.append(f"{(at.date() - day).days} days before the question")
    if not n.valid:
        parts.append("no longer true")
    text = n.text if n.kind == "message" else f"the user said: {n.text}"
    return f"[{', '.join(parts)}] {text}"


def text(found: list[Note], way: str, at: datetime) -> str:
    return "\n".join(line(n, at if way == "timed" else None) for n in found)
