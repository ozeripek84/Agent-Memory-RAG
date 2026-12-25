"""Choose the wording of the question to the model, on the dev questions only: evals/prompts.py --slice 1/8

The first wording was too strict: small models answered "I do not know" although the answer was in front of them. All
wordings follow the same notes, so a model reads the notes once.
"""

import argparse
import time

from common import chosen, kind, quick, save
from grade import gradable, grade

from agent_memory import config, models
from agent_memory.arrange import notes, text
from agent_memory.store import Memory

TEXT, YES_NO = {"type": "string"}, {"type": "boolean"}
SYSTEM = "You are the assistant of one user and remember earlier conversations with this user through notes."
RULES = (
    "The notes above are from earlier conversations with the user, each with the date it was said. "
    'In the question, "I" is the user. If notes contradict each other, the later one is right.'
)
WORDINGS = {
    "strict": (
        f"{RULES} Answer from the notes only.\nevidence: the words of the notes that answer the question, or empty.\n"
        "known: false if the notes do not say it. Something similar about another person, place or thing does not "
        "count.\nanswer: as short as possible.",
        {"evidence": TEXT, "known": YES_NO, "answer": TEXT},
    ),
    "quote": (
        f"{RULES}\nquote: copy the note or notes that help to answer the question.\n"
        'answer: the answer in a few words. Only if no note is about this, write "unknown".',
        {"quote": TEXT, "answer": TEXT},
    ),
    "steps": (
        f"{RULES}\nsteps: first copy the notes that matter, with their dates; then count, add up or compare the dates "
        "if the question asks for it. At most five short sentences.\n"
        'answer: the result in a few words. Only if no note is about this, write "unknown".',
        {"steps": TEXT, "answer": TEXT},
    ),
    "steps, then doubt": (
        f"{RULES}\nsteps: first copy the notes that matter, with their dates; then count, add up or compare the dates "
        "if the question asks for it. At most five short sentences.\nanswer: the result in a few words.\n"
        "known: true if the notes say it or it follows from them; false if they are about another person, place or "
        "thing than the question.",
        {"steps": TEXT, "answer": TEXT, "known": YES_NO},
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
            past = text(notes(memory, q.id, q.text, q.at, way), way, q.at)
            for name, (task, fields) in WORDINGS.items():
                form = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
                asked = f"Notes:\n{past}\n\n{task}\n\nToday is {q.at:%Y-%m-%d (%A)}.\nQuestion: {q.text}"
                began = time.perf_counter()
                try:
                    said, *_ = model.ask(SYSTEM, asked, form)
                except models.ModelError as error:
                    row["ways"][f"{way}, {name}"] = [{"verdict": "wrong", "error": str(error)}]
                    continue
                known = said.get("known", True) and said["answer"].strip(" .").lower() not in ("", "unknown")
                verdict = grade(q, known, said["answer"])
                took = round(time.perf_counter() - began, 1)
                row["ways"][f"{way}, {name}"] = [{"verdict": verdict, "said": said, "seconds": took}]
        rows[q.id] = row
        print(q.id, {way: runs[0]["verdict"] for way, runs in row["ways"].items()}, flush=True)
        save(f"dev_{args.name}_{args.slice.replace('/', 'of')}", {"model": config.LLM_MODEL, "rows": rows})


if __name__ == "__main__":
    main()
