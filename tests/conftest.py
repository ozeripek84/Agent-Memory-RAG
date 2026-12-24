import re
import zlib
from datetime import datetime

import numpy as np
import pytest

from agent_memory import config, store
from agent_memory.data import Conversation, Message


class FakeMeaning:
    """Texts are similar if they share words: enough for the logic, without a download."""

    def __init__(self, *_, **__):
        pass

    def embed(self, texts, **_):
        for text in texts:
            vector = np.zeros(384) + 1e-6
            for word in re.findall(r"[a-z]+", text.lower()):
                vector[zlib.crc32(word.encode()) % 384] += 1
            yield vector / np.linalg.norm(vector)

    def query_embed(self, text):
        return self.embed([text])


class FakeWords(FakeMeaning):
    def embed(self, texts, **_):
        for text in texts:
            words = sorted({zlib.crc32(w.encode()) for w in re.findall(r"[\w$-]+", text.lower())})
            yield type("Sparse", (), {"as_object": lambda self, w=words: {"indices": w, "values": [1.0] * len(w)}})()


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(store, "TextEmbedding", FakeMeaning)
    monkeypatch.setattr(store, "SparseTextEmbedding", FakeWords)


@pytest.fixture
def memory(tmp_path, fakes):
    """On a server if QDRANT_URL is set, as in one of the CI jobs; otherwise in a folder."""
    made = store.Memory(tmp_path / "memory", url=config.QDRANT_URL)
    yield made
    if config.QDRANT_URL:
        made.db.delete_collection(store.NAME)
    made.db.close()


def talk(name: str, day: str, *said: str) -> Conversation:
    """The user speaks first, then the assistant, in turn."""
    roles = ("user", "assistant")
    messages = [Message(f"{name}/{n}", roles[n % 2], text) for n, text in enumerate(said)]
    return Conversation(name, datetime.fromisoformat(day), messages)


class FakeModel:
    """Says what the test tells it to say, in turn, and remembers what it was asked."""

    def __init__(self, *said: dict):
        self.said, self.asked = list(said), []

    def ask(self, system: str, user: str, form: dict, **options):
        self.asked.append(user)
        said = self.said.pop(0)
        assert set(form["required"]) == set(said)
        return said, 100, 10
