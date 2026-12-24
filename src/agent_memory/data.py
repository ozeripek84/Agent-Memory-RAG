"""The published conversations (LongMemEval, MIT licence). Downloaded by this script, never stored in the repository."""

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import httpx

from . import config

FILE = "longmemeval_s_cleaned.json"  # 277 MB: about 48 conversations for each of 500 questions


@dataclass(frozen=True)
class Message:
    id: str  # user/conversation/number
    role: str  # user | assistant
    text: str
    evidence: bool = False  # marked by the authors of the data: the answer is in here


@dataclass(frozen=True)
class Conversation:
    id: str
    at: datetime
    messages: list[Message]


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    text: str
    at: datetime
    answer: str
    evidence: list[str]  # ids of the conversations the answer is in
    history: list[Conversation] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return not self.id.endswith("_abs")


def download(name: str = FILE) -> Path:
    target = config.DATA / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        with (
            httpx.stream("GET", f"{config.SOURCE}/{name}", timeout=120, follow_redirects=True) as reply,
            part.open("wb") as out,
        ):
            reply.raise_for_status()
            for block in reply.iter_bytes(1 << 20):
                out.write(block)
        part.rename(target)
    return target


def stream(path: Path) -> Iterator[dict]:
    """The items of a long JSON list, one at a time: the whole file does not fit well into the memory of a laptop."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as file:
        text = file.read(1 << 20).lstrip()[1:]
        while True:
            text = text.lstrip(" \n\r\t,")
            if text.startswith("]"):
                return
            try:
                item, end = decoder.raw_decode(text)
            except json.JSONDecodeError:
                more = file.read(1 << 20)
                if not more:
                    raise
                text += more
                continue
            yield item
            text = text[end:]


def when(text: str) -> datetime:
    """2023/05/30 (Tue) 23:40"""
    return datetime.strptime(text[:10] + text[-6:], "%Y/%m/%d %H:%M")


def question(raw: dict) -> Question:
    history = []
    sessions = zip(raw["haystack_session_ids"], raw["haystack_dates"], raw["haystack_sessions"], strict=True)
    for n, (name, at, messages) in enumerate(sessions):
        name = f"{raw['question_id']}/{n}-{name}"
        history.append(
            Conversation(
                name,
                when(at),
                [
                    Message(f"{name}/{i}", m["role"], m["content"], bool(m.get("has_answer")))
                    for i, m in enumerate(messages)
                    if m["content"].strip()
                ],
            )
        )
    history.sort(key=lambda c: c.at)  # the file is not sorted for every question
    evidence = [c.id for c in history if c.id.partition("/")[2].partition("-")[2] in raw["answer_session_ids"]]
    return Question(
        raw["question_id"],
        raw["question_type"],
        raw["question"],
        when(raw["question_date"]),
        str(raw["answer"]),
        evidence,
        history,
    )


def questions(ids: list[str]) -> Iterator[Question]:
    """The chosen questions with their conversations. Each is kept as a small file, so the big one is read once."""
    folder = config.CACHE / "histories"
    missing = {i for i in ids if not (folder / f"{i}.json").exists()}
    if missing:
        folder.mkdir(parents=True, exist_ok=True)
        for raw in stream(download()):
            if raw["question_id"] in missing:
                (folder / f"{raw['question_id']}.json").write_text(json.dumps(raw, ensure_ascii=False), "utf-8")
    for i in ids:
        yield question(json.loads((folder / f"{i}.json").read_text("utf-8")))


def as_dict(item) -> dict:
    return asdict(item)
