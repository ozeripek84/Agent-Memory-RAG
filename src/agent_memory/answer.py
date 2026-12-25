"""An answer from memory, or "I do not know". Answers are kept, and forgotten together with what they came from."""

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .arrange import notes, text
from .store import Memory, Note

SYSTEM = "You are the assistant of one user and remember earlier conversations with this user through notes."
RULES = (
    "The notes above are from earlier conversations with the user, each with the date it was said. "
    'In the question, "I" is the user. If notes contradict each other, the later one is right.'
)


def form(*fields: str) -> dict:
    texts = {name: {"type": "string"} for name in fields}
    return {"type": "object", "properties": texts, "required": list(fields), "additionalProperties": False}


# What stands after the notes, and the fields of the answer. Chosen on the dev questions, see evals/prompts.py.
WORDING = (
    f"{RULES}\nsteps: first copy the notes that matter, with their dates; then count, add up or compare the dates "
    "if the question asks for it. At most five short sentences.\n"
    'answer: the result in a few words. Only if no note is about this, write "unknown".',
    form("steps", "answer"),
)
UNKNOWN = "I do not know: you have not told me."


@dataclass
class Answer:
    known: bool
    text: str
    notes: list[Note] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    kept: bool = False  # it was answered before


def ask(model, found: list[Note], way: str, question: str, at: datetime, wording=WORDING, **options) -> Answer:
    past = text(found, way, at) or "(there are no notes)"
    task, fields = wording
    said, tokens_in, tokens_out = model.ask(
        SYSTEM, f"Notes:\n{past}\n\n{task}\n\nToday is {at:%Y-%m-%d (%A)}.\nQuestion: {question}", fields, **options
    )
    known = said.get("known", True) and said["answer"].strip(" .").lower() not in ("", "unknown")
    return Answer(known, said["answer"].strip() if known else UNKNOWN, found, tokens_in, tokens_out)


class Assistant:
    """The memory together with a model and the answers given so far."""

    def __init__(self, memory: Memory, model, folder: Path, way: str = "timed") -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.memory, self.model, self.way = memory, model, way
        self.answers, self.log = folder / "answers.sqlite", folder / "forgotten.jsonl"
        with closing(self.open()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS answers (user, question, day, answer, PRIMARY KEY (user, question, day))"
            )

    def open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.answers)
        db.execute("PRAGMA secure_delete = ON")  # overwrite deleted answers in the file
        return db

    def remember(self, user: str, conversation) -> None:
        self.memory.remember(user, conversation)
        self.drop_answers(user)  # they may be out of date now

    def ask(self, user: str, question: str, at: datetime) -> Answer:
        key = (user, question, f"{at:%Y-%m-%d}")  # "how many days ago" has another answer tomorrow
        with closing(self.open()) as db:
            row = db.execute("SELECT answer FROM answers WHERE (user, question, day) = (?, ?, ?)", key).fetchone()
        if row:
            return Answer(True, row[0], kept=True)
        answer = ask(self.model, notes(self.memory, user, question, at, self.way), self.way, question, at)
        if answer.known:
            with closing(self.open()) as db, db:
                db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?)", (*key, answer.text))
        return answer

    def drop_answers(self, user: str) -> int:
        with closing(self.open()) as db, db:
            return db.execute("DELETE FROM answers WHERE user = ?", (user,)).rowcount

    def forget(self, user: str, messages: set[str], everywhere: bool = True) -> dict:
        """Forget messages with all that came from them, and write down that it was done, but not what it was."""
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "user": hashlib.sha256(user.encode()).hexdigest()[:12],
            **self.memory.forget(user, messages, everywhere),
            "answers": self.drop_answers(user),  # all of them: an answer does not say everything it was made from
        }
        with self.log.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
        return entry
