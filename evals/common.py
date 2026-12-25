"""What the measuring scripts share. Run as a script it fetches the conversations of a set: common.py dev"""

import json
import sys
from pathlib import Path

import numpy as np

from agent_memory.data import Question, questions
from agent_memory.store import Memory

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def chosen(part: str, share: str = "1/1") -> list[Question]:
    """The questions of `dev` or `test`; "2/4" is the second of four equal shares."""
    ids = json.loads((HERE / "selection.json").read_text("utf-8"))[part]
    n, m = map(int, share.split("/"))
    return questions(ids[n - 1 :: m])


def kind(q: Question) -> str:
    return q.kind if q.answerable else "no answer"


class Once:
    """A search model that computes the vector of a text once. Measuring reads the same conversations several times."""

    def __init__(self, model) -> None:
        self.model, self.known = model, {}

    def embed(self, texts, **options):
        missing = [text for text in dict.fromkeys(texts) if text not in self.known]
        if missing:
            self.known.update(zip(missing, self.model.embed(missing, **options), strict=True))
        return [self.known[text] for text in texts]

    def query_embed(self, text):
        return self.model.query_embed(text)


def quick(memory: Memory, models: dict) -> Memory:
    """Let several memories share their search models and vectors."""
    memory.meaning = models.setdefault("meaning", Once(memory.meaning))
    memory.words = models.setdefault("words", Once(memory.words))
    return memory


def save(name: str, body: dict) -> None:
    def plain(value):
        return value.item() if isinstance(value, np.generic) else str(value)

    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(body, indent=1, ensure_ascii=False, default=plain)
    (RESULTS / f"{name}.json").write_text(text + "\n", "utf-8")


if __name__ == "__main__":
    from agent_memory import config

    print(len(list(chosen(sys.argv[1]))), "histories")
    Memory(config.CACHE / "first")  # fetches the search models
