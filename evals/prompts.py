"""Choose the wording of the question to the model, on the dev questions only: evals/prompts.py --slice 1/8

The first wording was too strict: small models answered "I do not know" although the answer was in front of them. All
wordings follow the same notes, so a model reads the notes once.
"""

import argparse
import time

from common import chosen, kind, quick, save
from grade import gradable, grade

from agent_memory import config, models
from agent_memory.answer import RULES, WORDING, ask, form
from agent_memory.arrange import notes
from agent_memory.store import Memory


def with_doubt(*fields: str) -> dict:
    shape = form(*fields)
    shape["properties"]["known"] = {"type": "boolean"}
    return shape


WORDINGS = {
    "strict": (
        f"{RULES} Answer from the notes only.\nevidence: the words of the notes that answer the question, or empty.\n"
        "known: false if the notes do not say it. Something similar about another person, place or thing does not "
        "count.\nanswer: as short as possible.",
        with_doubt("evidence", "known", "answer"),
    ),
    "quote": (
        f"{RULES}\nquote: copy the note or notes that help to answer the question.\n"
        'answer: the answer in a few words. Only if no note is about this, write "unknown".',
        form("quote", "answer"),
    ),
    "steps": WORDING,
    "steps, then doubt": (
        f"{RULES}\nsteps: first copy the notes that matter, with their dates; then count, add up or compare the dates "
        "if the question asks for it. At most five short sentences.\nanswer: the result in a few words.\n"
        "known: true if the notes say it or it follows from them; false if they are about another person, place or "
        "thing than the question.",
        with_doubt("steps", "answer", "known"),
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="dev", choices=("dev",))
    parser.add_argument("--slice", default="1/1")
    parser.add_argument("--name", default="prompts")
    args = parser.parse_args()
    model, rows = models.connect(), {}
    memory = quick(Memory(config.CACHE / "prompts", url=config.QDRANT_URL), {})
    for q in filter(gradable, chosen(args.set, args.slice)):
        for conversation in q.history:
            memory.remember(q.id, conversation)
        row = {"kind": kind(q), "question": q.text, "expected": q.answer, "ways": {}}
        for way in ("search", "facts", "timed"):
            found = notes(memory, q.id, q.text, q.at, way)
            for name, wording in WORDINGS.items():
                began = time.perf_counter()
                try:
                    said = ask(model, found, way, q.text, q.at, wording)
                except models.ModelError as error:
                    row["ways"][f"{way}, {name}"] = [{"verdict": "wrong", "error": str(error)}]
                    continue
                verdict, took = grade(q, said.known, said.text), round(time.perf_counter() - began, 1)
                row["ways"][f"{way}, {name}"] = [{"verdict": verdict, "answer": said.text, "seconds": took}]
        rows[q.id] = row
        print(q.id, {way: runs[0]["verdict"] for way, runs in row["ways"].items()}, flush=True)
        save(f"dev_{args.name}_{args.slice.replace('/', 'of')}", {"model": config.LLM_MODEL, "rows": rows})


if __name__ == "__main__":
    main()
