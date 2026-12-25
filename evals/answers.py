"""The same questions answered by a model, once for every arrangement and run.

    uv run python evals/answers.py --set dev --slice 1/4 --runs 3

Every arrangement gets the same model, the same instructions and the same room for text. Two more rows are a control:
the facts with their dates shuffled.
"""

import argparse
import time
from dataclasses import replace

from common import chosen, kind, quick, save
from grade import gradable, grade
from search import shuffled

from agent_memory import config, models
from agent_memory.answer import ask
from agent_memory.arrange import WAYS, notes
from agent_memory.store import Memory

HEAT = 0.3  # with 0 every run would give the same answer and hide how much of a result is luck


def answers(model, found: list, way: str, q, runs: int) -> list[dict]:
    rows = []
    for seed in range(1, runs + 1):
        began = time.perf_counter()
        try:
            said = ask(model, found, way, q.text, q.at, seed=seed, temperature=HEAT)
        except models.ModelError as error:  # an answer that broke off is a wrong answer, not a missing one
            rows.append({"verdict": "wrong" if q.answerable else "invented", "error": str(error)})
            continue
        rows.append(
            {
                "verdict": grade(q, said.known, said.text),
                "answer": said.text if said.known else None,
                "tokens_in": said.tokens_in,
                "tokens_out": said.tokens_out,
                "seconds": round(time.perf_counter() - began, 1),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="dev", choices=("dev", "test"))
    parser.add_argument("--slice", default="1/1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--name", default="answers")
    args = parser.parse_args()
    model, shared, rows = models.connect(), {}, {}
    memory = quick(Memory(config.CACHE / "answers", url=config.QDRANT_URL), shared)
    for q in filter(gradable, chosen(args.set, args.slice)):
        for conversation in q.history:
            memory.remember(q.id, conversation)
        row = {"kind": kind(q), "question": q.text, "expected": q.answer, "ways": {}}
        for way in WAYS:
            row["ways"][way] = answers(model, notes(memory, q.id, q.text, q.at, way), way, q, args.runs)
        if kind(q) in ("knowledge-update", "temporal-reasoning"):
            other, user = shuffled(q), f"{q.id}~shuffled"
            for conversation in other.history:
                memory.remember(user, conversation)
            for way in ("facts", "timed"):
                found = notes(memory, user, q.text, q.at, way)
                row["ways"][f"{way}, dates shuffled"] = answers(model, found, way, replace(q, history=[]), args.runs)
        rows[q.id] = row
        print(q.id, {way: [r["verdict"] for r in runs] for way, runs in row["ways"].items()}, flush=True)
        name = f"{args.set}_{args.name}" + ("" if args.slice == "1/1" else "_" + args.slice.replace("/", "of"))
        save(name, {"model": config.LLM_MODEL, "context_tokens": config.CONTEXT_TOKENS, "rows": rows})


if __name__ == "__main__":
    main()
