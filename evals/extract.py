"""Facts written by rules, by a language model, and by Mem0: the same few conversations for all three.

    uv run --group mem0 python evals/extract.py --set dev --slice 1/4 --runs 3

A small model on a processor needs one or two minutes for a conversation, so this part has fewer questions, and next to
the conversations with the answer only some of the others. Its numbers cannot be compared with those of the full
histories, which is why the plain search is measured here again.
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from dataclasses import replace
from datetime import datetime

os.environ["MEM0_TELEMETRY"] = "False"  # it is on by default, and must be off before the import

from answers import answers  # noqa: E402
from common import chosen, kind, quick, save  # noqa: E402
from grade import gradable, says  # noqa: E402
from search import ROOMS, conversations  # noqa: E402

from agent_memory import config, models  # noqa: E402
from agent_memory.arrange import arranged, ranked  # noqa: E402
from agent_memory.changes import values  # noqa: E402
from agent_memory.data import Conversation, Question  # noqa: E402
from agent_memory.extract import ByModel, by_rules  # noqa: E402
from agent_memory.store import MEANING, Memory, Note  # noqa: E402

SIZES = {
    "knowledge-update": 12,
    "temporal-reasoning": 12,
    "multi-session": 8,
    "single-session-user": 4,
    "no answer": 4,
}
OTHERS = 4  # conversations without the answer; Mem0 needs about seven minutes for one
SAID_ONCE = ("knowledge-update", "single-session-user")  # the expected answer is something the user said


def small(q: Question) -> Question:
    """The conversations with the answer and a few others, drawn by the hash of their name."""
    others = sorted(
        (c for c in q.history if c.id not in q.evidence), key=lambda c: hashlib.sha256(c.id.encode()).hexdigest()
    )
    kept = {*q.evidence, *(c.id for c in others[:OTHERS])}
    return replace(q, history=[c for c in q.history if c.id in kept])


def few(part: str, share: str) -> list[Question]:
    """The first questions of every kind, in the order of the selection."""
    count: Counter = Counter()
    wanted = []
    for q in filter(gradable, chosen(part)):
        count[kind(q)] += 1
        if count[kind(q)] <= SIZES.get(kind(q), 0) // (4 if part == "dev" else 1):
            wanted.append(small(q))
    n, m = map(int, share.split("/"))
    return wanted[n - 1 :: m]


class Mem0:
    """Mem0 (open source) as its documentation sets it up, with the same model, search model and Qdrant server."""

    def __init__(self) -> None:
        from mem0 import Memory as Library

        folder = config.CACHE / "mem0"
        folder.mkdir(parents=True, exist_ok=True)
        self.history = folder / "history.db"
        server = {"host": "localhost", "port": 6333} if config.QDRANT_URL else {"path": str(folder / "qdrant")}
        self.library = Library.from_config(
            {
                "llm": {"provider": "ollama", "config": {"model": config.LLM_MODEL, "temperature": 0}},
                "embedder": {"provider": "fastembed", "config": {"model": MEANING, "embedding_dims": 384}},
                "vector_store": {
                    "provider": "qdrant",
                    "config": {"collection_name": "mem0", "embedding_model_dims": 384, **server},
                },
                "history_db_path": str(self.history),
            }
        )
        self.cost: Counter = Counter()
        chat = self.library.llm.client.chat

        def counted(**options):
            reply = chat(**options, think=False)  # as for all other answers here; the library has no setting for it
            self.cost["tokens_in"] += reply.prompt_eval_count or 0
            self.cost["tokens_out"] += reply.eval_count or 0
            self.cost["calls"] += 1
            return reply

        self.library.llm.client.chat = counted

    def remember(self, user: str, conversation: Conversation) -> list[str]:
        said = self.library.add(
            [{"role": m.role, "content": m.text} for m in conversation.messages],
            user_id=user,
            metadata={"conversation": conversation.id, "said": conversation.at.isoformat()},
            # The open-source version takes no date for old messages and would think that they were written today.
            prompt=f"These messages were written on {conversation.at:%Y-%m-%d}. Use that as the Observation Date.",
        )
        return [record["memory"] for record in said["results"]]

    def search(self, user: str, question: str) -> list[Note]:
        found = self.library.search(question, filters={"user_id": user}, top_k=150)["results"]
        return [
            Note(
                r["id"],
                r["user_id"],
                "fact",
                r["memory"],
                datetime.fromisoformat(r["metadata"]["said"]),
                (r["metadata"]["conversation"] + "/",),
            )
            for r in found
        ]

    def forget(self, user: str, names: set[str]) -> dict:
        """Delete the facts of some conversations the way the library offers it, then look into its files."""
        records = self.library.get_all(filters={"user_id": user}, top_k=1000)["results"]
        doomed = [r for r in records if r["metadata"]["conversation"] in names]
        for r in doomed:
            self.library.delete(r["id"])
        texts = {r["memory"] for r in doomed}
        with closing(sqlite3.connect(self.history)) as db:
            tables = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            rows = [json.dumps(row, default=str) for table in tables for row in db.execute(f"SELECT * FROM {table}")]
        return {
            "deleted": len(doomed),
            "still in its history": sum(any(json.dumps(text)[1:-1] in row for row in rows) for text in texts),
            "still found": sum(n.text in texts for n in self.search(user, next(iter(texts), "anything"))),
        }


def unsupported(fact: str, conversation: Conversation) -> set[str]:
    """Numbers in a fact that nobody said. Dates are left out: working them out from "yesterday" is allowed."""
    fact = re.sub(r"\b\d{4}(?:-\d{2}){0,2}\b|\b(?:January|February|March|April|May|June|July|August|September|October|"
                  r"November|December) \d{1,2}(?:st|nd|rd|th)?\b|\b\d{1,2} (?:January|February|March|April|May|June|"
                  r"July|August|September|October|November|December)\b", " ", fact)  # fmt: skip
    return values(fact) - values(" ".join(m.text for m in conversation.messages))


def quality(q: Question, facts: dict[str, list[str]]) -> dict:
    """What an extractor made of this question's conversations."""
    by_id = {c.id: c for c in q.history}
    row = {
        "facts": sum(map(len, facts.values())),
        "letters": sum(len(f) for texts in facts.values() for f in texts),
        "with a number nobody said": sum(bool(unsupported(f, by_id[c])) for c, texts in facts.items() for f in texts),
        "evidence without a fact": sum(not facts.get(c) for c in q.evidence),
    }
    if kind(q) in SAID_ONCE:
        last = facts.get(q.evidence[-1], [])
        row["answer kept"] = any(says(f, q) for f in last)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="dev", choices=("dev", "test"))
    parser.add_argument("--slice", default="1/1")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    model, rows = models.connect(), {}
    by_model = ByModel(model)
    memory, library = quick(Memory(config.CACHE / "extract", url=config.QDRANT_URL), {}), Mem0()
    questions = few(args.set, args.slice)
    for q in questions:
        row = {
            "kind": kind(q),
            "question": q.text,
            "expected": q.answer,
            "conversations": len(q.history),
            "evidence": len(q.evidence),
            "write": {},
        }
        for name, extract in (("rules", by_rules), ("model", by_model)):
            memory.extract, user, began = extract, f"{q.id}~{name}", time.perf_counter()
            before, failed = (by_model.tokens_in, by_model.tokens_out), 0
            for conversation in q.history:
                try:
                    memory.remember(user, conversation)
                except models.ModelError:  # it broke off: nothing is learned from this conversation
                    failed += 1
            facts: dict[str, list[str]] = {}
            for r in memory.records(user, kind="fact"):
                facts.setdefault(conversations([r])[0], []).append(r.text)
            row["write"][name] = {
                "seconds": round(time.perf_counter() - began, 1),
                "tokens_in": by_model.tokens_in - before[0],
                "tokens_out": by_model.tokens_out - before[1],
                "failed": failed,
                "replaced": sum(not r.valid for r in memory.records(user, kind="fact")),
                **quality(q, facts),
            }
        before, began, facts = library.cost.copy(), time.perf_counter(), {}
        for conversation in q.history:
            facts[conversation.id] = library.remember(q.id, conversation)
        spent = library.cost - before
        row["write"]["mem0"] = {"seconds": round(time.perf_counter() - began, 1), **spent, **quality(q, facts)}
        row["facts"] = {"model": [r.text for r in memory.records(f"{q.id}~model", kind="fact")], "mem0": facts}
        rows[q.id] = row
        print(q.id, row["write"], flush=True)
    for q in questions:  # now that everybody's records are in
        found = {"search": ranked(memory, f"{q.id}~rules", q.text, q.at, "search")}
        for name in ("rules", "model"):
            for way in ("facts", "timed"):
                found[f"{way}, {name}"] = ranked(memory, f"{q.id}~{name}", q.text, q.at, way)
        found["mem0"] = library.search(q.id, q.text)
        row = rows[q.id]
        row["foreign"] = {way: sum(n.user.partition("~")[0] != q.id for n in notes) for way, notes in found.items()}
        row["rooms"], row["ways"] = {}, {}
        for way, notes in found.items():
            plain = way.partition(",")[0].replace("mem0", "facts")
            row["rooms"][way] = {
                room: len(set(q.evidence) & set(conversations(arranged(notes, plain, q.at, room)))) for room in ROOMS
            }
            row["ways"][way] = answers(model, arranged(notes, plain, q.at, config.CONTEXT_TOKENS), plain, q, args.runs)
        print(q.id, {way: [r["verdict"] for r in runs] for way, runs in row["ways"].items()}, flush=True)
        row["mem0 forgets"] = library.forget(q.id, set(q.evidence))
        name = f"{args.set}_extract" + ("" if args.slice == "1/1" else "_" + args.slice.replace("/", "of"))
        save(name, {"model": config.LLM_MODEL, "others": OTHERS, "rows": rows})


if __name__ == "__main__":
    main()
