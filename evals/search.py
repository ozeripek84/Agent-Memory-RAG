"""What each arrangement puts in front of the model, measured without a model.

    uv run python evals/search.py --set dev --slice 1/4

All users of a slice are in one collection. Per question and arrangement: is the evidence among the first records, is it
in the context at several sizes, does the replaced value come along? Then the controls: dates shuffled, messages
forgotten, memory emptied, and records of other users counted.
"""

import argparse
import json
import random
import time
from dataclasses import replace

from common import HERE, chosen, kind, quick, save
from grade import says

from agent_memory import config
from agent_memory.arrange import WAYS, arranged, ranked, text
from agent_memory.data import Question
from agent_memory.store import Memory, Note, tokens

ROOMS = (250, 500, 1000, 2000, 4000)
FIRST = (1, 3, 5, 10, 20)
VALUES = json.loads((HERE / "old_values.json").read_text("utf-8"))
OLD, NEW = VALUES["dev"] | VALUES["test"], VALUES["new"]
SHOWING = [way for way in WAYS if way != "none"]


def evidence(q: Question) -> set[str]:
    """The messages that the authors of the data marked as holding the answer."""
    return {m.id for c in q.history if c.id in q.evidence for m in c.messages if m.evidence}


def conversations(notes: list[Note]) -> list[str]:
    return [n.sources[0].rpartition("/")[0] for n in notes]


def changed(q: Question) -> dict | None:
    """For a question about something that changed: does a note say the new value, does it say the old one?"""
    old = OLD.get(q.id)
    if not old:
        return None
    return {
        "new": lambda n: (
            conversations([n])[0] == q.evidence[-1]
            and (says(n.text, q) or any(value in n.text for value in NEW.get(q.id, ())))
        ),
        "old": lambda n: conversations([n])[0] in q.evidence[:-1] and any(value in n.text for value in old),
    }


def place(notes: list[Note], wanted) -> int | None:
    return next((i for i, n in enumerate(notes, 1) if wanted(n)), None)


def look(memory: Memory, user: str, q: Question, way: str) -> dict:
    began = time.perf_counter()
    found = ranked(memory, user, q.text, q.at, way)
    row = {"way": way, "seconds": round(time.perf_counter() - began, 4), "foreign": sum(n.user != user for n in found)}
    wanted, heard = set(q.evidence), evidence(q)
    seen = conversations(found)
    row["first"] = {k: len(wanted & set(seen[:k])) for k in FIRST}
    values = changed(q)
    if values:
        row["old_place"], row["new_place"] = place(found, values["old"]), place(found, values["new"])
    row["rooms"] = {}
    for room in ROOMS:
        notes = arranged(found, way, q.at, room)
        sources = {s for n in notes for s in n.sources}
        entry = {
            "tokens": tokens(text(notes, way, q.at)),
            "conversations": len(wanted & set(conversations(notes))),
            "messages": len(heard & sources),
        }
        if values:
            entry["new"] = any(map(values["new"], notes))
            entry["old"] = any(map(values["old"], notes))
            entry["old_unmarked"] = any(n.valid for n in filter(values["old"], notes))
        row["rooms"][room] = entry
    return row


def shuffled(q: Question) -> Question:
    """The same conversations with their dates dealt out at random."""
    dates = [c.at for c in q.history]
    random.Random(q.id).shuffle(dates)
    return replace(
        q, history=sorted((replace(c, at=at) for c, at in zip(q.history, dates, strict=True)), key=lambda c: c.at)
    )


def still_said(memory: Memory, user: str, q: Question) -> dict:
    """In how many ways does the context still contain the answer, after it was forgotten?"""
    said = {}
    for way in SHOWING:
        notes = arranged(ranked(memory, user, q.text, q.at, way), way, q.at, config.CONTEXT_TOKENS)
        said[way] = {
            "sources": sum(bool(evidence(q) & set(n.sources)) for n in notes),
            "answer": sum(says(n.text, q) for n in notes),
        }
    return said


def write(memory: Memory, user: str, q: Question) -> dict:
    before, began = dict(memory.cost), time.perf_counter()
    for conversation in q.history:
        memory.remember(user, conversation)
    cost = {name: count - before.get(name, 0) for name, count in memory.cost.items()}
    return {"seconds": round(time.perf_counter() - began, 2), **cost}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="dev", choices=("dev", "test"))
    parser.add_argument("--slice", default="1/1")
    args = parser.parse_args()
    memory = quick(Memory(config.CACHE / "measure", url=config.QDRANT_URL), {})
    asked, rows = list(chosen(args.set, args.slice)), {}
    for q in asked:
        rows[q.id] = {
            "kind": kind(q),
            "conversations": len(q.history),
            "days": (q.at - q.history[0].at).days,
            "evidence": len(q.evidence),
            "messages": len(evidence(q)),
            "write": write(memory, q.id, q),
        }
        for name in ("message", "fact"):
            records = memory.records(q.id, kind=name)
            rows[q.id][name] = {
                "records": len(records),
                "letters": sum(len(r.text) for r in records),
                "evidence": len(evidence(q) & {s for r in records for s in r.sources}),
            }
        print(q.id, rows[q.id]["write"], flush=True)
    for q in asked:  # now that everybody's records are in
        row = rows[q.id]
        row["ways"] = [look(memory, q.id, q, way) for way in SHOWING]
        if kind(q) in ("knowledge-update", "temporal-reasoning"):
            other, user = shuffled(q), f"{q.id}~shuffled"
            write(memory, user, other)
            row["shuffled"] = [look(memory, user, replace(q, history=other.history), way) for way in SHOWING]
        if kind(q) in ("knowledge-update", "single-session-user"):
            row["before_forgetting"] = still_said(memory, q.id, q)
            for name, everywhere in (("forgotten", False), ("forgotten_everywhere", True)):
                user = f"{q.id}~{name}"
                write(memory, user, q)
                row[name] = {
                    "removed": memory.forget(user, evidence(q), everywhere),
                    "left": still_said(memory, user, q),
                }
        memory.forget(q.id, {m.id for c in q.history for m in c.messages})
        row["emptied"] = sum(len(ranked(memory, q.id, q.text, q.at, way)) for way in SHOWING)
        print(q.id, "done", flush=True)
    save(f"{args.set}_search" + ("" if args.slice == "1/1" else "_" + args.slice.replace("/", "of")), {"rows": rows})


if __name__ == "__main__":
    main()
