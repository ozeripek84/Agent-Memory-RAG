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


def notes(memory: Memory, user: str, question: str, at: datetime, way: str, room: int | None = None) -> list[Note]:
    """What the model gets to read, in the order it reads it."""
    room = room or config.CONTEXT_TOKENS
    match way:
        case "none":
            return []
        case "recent":
            return fill(memory.records(user, kind="message")[::-1], room)[::-1]
        case "search":
            return fill(memory.search(user, question, "message"), room)
        case "facts":
            return fill(memory.search(user, question, "fact", valid=True), room)
        case "timed":
            # What is no longer true matters for "what did I do first?", and misleads for "where do I live?".
            valid = None if clock.about_time(question) else True
            found = memory.search(user, question, "fact", valid=valid, window=clock.period(question, at.date()))
            return sorted(fill(found, room, at), key=lambda n: (n.at, n.id))
    raise ValueError(f"{way!r} is not one of {', '.join(WAYS)}")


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
