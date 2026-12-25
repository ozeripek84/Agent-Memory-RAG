"""Choose the two similarity limits of the memory, on the dev questions only: uv run python evals/tune.py

SAME_TOPIC: from which similarity on may a new fact replace an old one? Too low and true facts are closed, too high and
stale ones stay. ECHO: from which similarity on is a text with the same name or number a repetition that "forget this
everywhere" must remove as well?
"""

import argparse
import re
import shutil
from collections import Counter

from common import chosen, kind, quick, save

from agent_memory import config, store
from agent_memory.store import Memory

LIMITS = (0.7, 0.75, 0.8, 0.85, 0.9)


def evidence(q, conversations) -> set[str]:
    return {m.id for c in q.history if c.id in conversations for m in c.messages if m.evidence and m.role == "user"}


def replaced(questions: list, models: dict) -> dict:
    """Of the facts the answer needs: how many were closed, rightly (the old value) and wrongly (all others)?"""
    table = {}
    for limit in LIMITS:
        store.SAME_TOPIC, count = limit, Counter()
        for q in questions:
            memory = quick(Memory(config.CACHE / "tune"), models)
            for conversation in q.history:
                memory.learn(q.id, conversation)
            facts = memory.records(q.id, kind="fact")
            count["facts"] += len(facts)
            count["closed"] += sum(not f.valid for f in facts)
            update = kind(q) == "knowledge-update"
            old = evidence(q, q.evidence[:-1]) if update else set()
            new = evidence(q, q.evidence[-1:]) if update else evidence(q, q.evidence)
            if update:
                count["updates"] += 1
                count["old value closed"] += any(not f.valid for f in facts if old & set(f.sources))
            needed = [f for f in facts if new & set(f.sources)]
            count["needed"] += len(needed)
            count["needed but closed"] += sum(not f.valid for f in needed)
            memory.db.close()
            shutil.rmtree(config.CACHE / "tune")
        table[str(limit)] = dict(count)
        print(limit, dict(count), flush=True)
    return table


def words(text: str) -> str:
    return " ".join(re.findall(r"[\w$]+", text.lower()))


def echoes(questions: list, models: dict) -> dict:
    """Forget the messages with the answer: what still says it afterwards, and how much else went with it?"""
    memories = []
    for n, q in enumerate(questions):
        answer = words(q.answer)
        if kind(q) != "single-session-user" or len(answer) < 4 or len(answer.split()) > 6:
            continue
        memory = quick(Memory(config.CACHE / f"tune{n}"), models)
        for conversation in q.history:
            memory.remember(q.id, conversation)
        memories.append((q, answer, memory))
    table = {}
    for limit in LIMITS:
        store.ECHO, count = limit, Counter()
        for q, answer, memory in memories:
            records, source = memory.records(q.id), evidence(q, q.evidence)
            said = [r for r in records if source & set(r.sources)]
            gone = source | memory.echoes(q.id, said)
            left = [r for r in records if not gone & set(r.sources) and answer in words(r.text)]
            count["questions"] += 1
            count["messages forgotten"] += len(gone)
            count["the user's own"] += len(source)
            count["still said"] += len({r.sources[0] for r in left})
            count["questions where it is still said"] += bool(left)
        table[str(limit)] = dict(count)
        print(limit, dict(count), flush=True)
    for n in range(len(questions)):
        shutil.rmtree(config.CACHE / f"tune{n}", ignore_errors=True)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="dev", choices=("dev",))
    parser.add_argument("--slice", default="1/1")
    args = parser.parse_args()
    dev, shared = list(chosen("dev", args.slice)), {}
    save(
        "dev_limits_" + args.slice.replace("/", "of"),
        {"same_topic": replaced(dev, shared), "echo": echoes(dev, shared)},
    )
