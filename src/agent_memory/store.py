"""The memory itself, in Qdrant: messages as they were said, and the facts taken from them.

All users share one collection. Whose memory is searched is decided inside the search, never afterwards: the filter is
part of every query, the weight of a word is counted over this user's records only, and a server refuses a query that
names no user.
"""

import math
import re
import sqlite3
import uuid
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from . import clock, config
from .data import Conversation, Message
from .extract import by_rules

MEANING, WORDS = "BAAI/bge-small-en-v1.5", "Qdrant/bm25"
NAME = "memory"
SAME_TOPIC = 0.8  # chosen on the dev questions: from this similarity on, a new fact can replace an old one
ECHO = 0.75  # chosen on the dev questions: from here on, a text with the same number or name repeats what was said
Match, Condition = models.MatchValue, models.FieldCondition


@dataclass(frozen=True)
class Note:
    """One record, as it is shown to the model."""

    id: str
    user: str
    kind: str  # message | fact
    text: str
    at: datetime  # when it was said
    sources: tuple[str, ...]  # the messages it was taken from
    valid: bool = True
    about: tuple[date, date] | None = None  # when it happened, if the text says so


def tokens(text: str) -> int:
    """An estimate that needs no model: about four letters each."""
    return math.ceil(len(text) / 4)


def seconds(day: date | datetime, end: bool = False) -> float:
    if not isinstance(day, datetime):
        day = datetime.combine(day, time.max if end else time.min)
    return day.timestamp()


class Memory:
    def __init__(self, folder: Path | None = None, url: str = "", extract=by_rules) -> None:
        """`extract` turns a conversation into facts: a list of (message ids, text)."""
        self.extract, self.folder = extract, None if url else Path(folder or config.CACHE / "memory")
        options = {"cache_dir": str(config.CACHE / "models"), "threads": config.THREADS}
        self.meaning, self.words = TextEmbedding(MEANING, **options), SparseTextEmbedding(WORDS, **options)
        self.db = QdrantClient(url=url, timeout=60) if url else QdrantClient(path=str(self.folder))
        self.cost: Counter = Counter()  # what writing has cost so far
        if not self.db.collection_exists(NAME):
            self.create(server=bool(url))

    def create(self, server: bool) -> None:
        size = self.db.get_embedding_size(MEANING)
        self.db.create_collection(
            NAME,
            vectors_config={"meaning": models.VectorParams(size=size, distance=models.Distance.COSINE)},
            sparse_vectors_config={"words": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            strict_mode_config=models.StrictModeConfig(enabled=True, require_tenant_filter=True) if server else None,
        )
        if server:  # on this computer every search reads everything, an index would do nothing
            keyword = models.KeywordIndexType.KEYWORD
            self.db.create_payload_index(NAME, "user", models.KeywordIndexParams(type=keyword, is_tenant=True))
            for field, kind in [("kind", "keyword"), ("conversation", "keyword"), ("sources", "keyword")]:
                self.db.create_payload_index(NAME, field, kind)
            for field, kind in [("valid", "bool"), ("at", "float"), ("from", "float"), ("to", "float")]:
                self.db.create_payload_index(NAME, field, kind)

    # Writing

    def remember(self, user: str, conversation: Conversation) -> None:
        pieces = [
            ((message.id,), f"{message.role}: {part}")
            for message in conversation.messages
            for part in cut(message.text, config.PIECE_CHARS)
        ]
        self.write(user, "message", conversation, pieces)
        self.learn(user, conversation)

    def learn(self, user: str, conversation: Conversation) -> None:
        for new, vector in self.write(user, "fact", conversation, list(dict.fromkeys(self.extract(conversation)))):
            self.replace(new, vector)

    def write(self, user: str, kind: str, conversation: Conversation, items: list) -> list[tuple[Note, list[float]]]:
        if not items:
            return []
        texts = [text for _, text in items]
        meaning, words = list(self.meaning.embed(texts, batch_size=32)), list(self.words.embed(texts))
        written, points = [], []
        for n, ((sources, text), m, w) in enumerate(zip(items, meaning, words, strict=True)):
            about = clock.period(text, conversation.at.date()) if kind == "fact" else None
            payload = {
                "user": user,
                "kind": kind,
                "text": text,
                "at": seconds(conversation.at),
                "conversation": conversation.id,
                "sources": list(sources),
                "place": n,  # in the conversation
                "valid": True,
                "from": seconds(about[0]) if about else seconds(conversation.at),
                "to": seconds(about[1], end=True) if about else seconds(conversation.at),
                "dated": bool(about),
            }
            name = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{user}/{kind}/{conversation.id}/{sources}/{text}"))
            vector = {"meaning": m.tolist(), "words": models.SparseVector(**w.as_object())}
            points.append(models.PointStruct(id=name, vector=vector, payload=payload))
            written.append((note(name, payload), vector["meaning"]))
        self.db.upsert(NAME, points)
        self.cost["records"] += len(points)
        self.cost[f"{kind}_tokens_embedded"] += sum(map(tokens, texts))
        return written

    def replace(self, new: Note, vector: list[float]) -> None:
        """The most similar older fact stops being valid if the new one says something else about the same thing. It is
        not deleted: a question about the past still needs it. A fact that arrives late can itself be the older one."""
        for older in (True, False):
            time = models.Range(lt=seconds(new.at)) if older else models.Range(gt=seconds(new.at))
            chosen = models.Filter(must=[*of(new.user, kind="fact", valid=True), Condition(key="at", range=time)])
            hits = self.db.query_points(NAME, query=vector, using="meaning", limit=1, query_filter=chosen).points
            if not hits or hits[0].score < SAME_TOPIC:
                continue
            first, second = (hits[0].payload["text"], new.text) if older else (new.text, hits[0].payload["text"])
            if says_something_else(second, first):
                self.db.set_payload(NAME, {"valid": False}, points=[str(hits[0].id) if older else new.id])
                self.cost["replaced"] += 1

    # Forgetting

    def forget(self, user: str, messages: set[str], everywhere: bool = False) -> dict:
        """Remove messages and everything that was made from them. With `everywhere` also the reply to each of them and
        whatever repeats what they said, in any conversation."""
        gone, said = set(messages), [r for r in self.records(user) if messages & set(r.sources)]
        if everywhere:
            gone |= self.echoes(user, said)
        doomed = [r for r in self.records(user) if gone & set(r.sources)]
        self.delete([r.id for r in doomed])
        again = {source for r in doomed for source in r.sources} - gone
        if again:  # facts that also had other sources: read again what is left of these conversations
            left = [r for r in self.records(user, kind="message") if again & set(r.sources)]
            self.read_again(user, left)
        counts = {kind: sum(r.kind == kind for r in doomed) for kind in ("message", "fact")}
        return {"messages": len(gone), "records": counts["message"], "facts": counts["fact"]}

    def echoes(self, user: str, said: list[Note]) -> set[str]:
        """The messages that repeat something: similar, and with a number or a name in common."""
        found, all_messages = set(), [r.sources[0] for r in self.records(user, kind="message")]
        order = list(dict.fromkeys(all_messages))
        for source in {source for r in said for source in r.sources if source in order}:
            reply = order[order.index(source) + 1 : order.index(source) + 2]
            found |= {r for r in reply if r.rpartition("/")[0] == source.rpartition("/")[0]}
        for r in said:
            marks = values(r.text) | names(r.text)
            if r.kind == "fact" and marks:
                vector = next(iter(self.meaning.embed([r.text]))).tolist()
                hits = self.db.query_points(
                    NAME, query=vector, using="meaning", limit=50, query_filter=models.Filter(must=of(user))
                ).points
                for hit in hits:
                    text = hit.payload["text"]
                    if hit.score >= ECHO and marks & (values(text) | names(text)):
                        found |= set(hit.payload["sources"])
        return found

    def read_again(self, user: str, left: list[Note]) -> None:
        known = {r.text for r in self.records(user, kind="fact")}
        for name in dict.fromkeys(r.sources[0].rpartition("/")[0] for r in left):
            mine = [r for r in left if r.sources[0].rpartition("/")[0] == name]
            texts: dict[str, str] = {}
            for r in mine:
                role, _, text = r.text.partition(": ")
                texts[r.sources[0]] = f"{texts[r.sources[0]]} {text}" if r.sources[0] in texts else r.text
            messages = [Message(i, *t.split(": ", 1)) for i, t in texts.items()]
            rest = Conversation(name, mine[0].at, messages)
            facts = [f for f in dict.fromkeys(self.extract(rest)) if f[1] not in known]
            for new, vector in self.write(user, "fact", rest, facts):
                self.replace(new, vector)

    def delete(self, ids: list[str]) -> None:
        if ids:
            self.db.delete(NAME, models.PointIdsList(points=ids))
        if self.folder:
            # SQLite only marks deleted rows as free; the words stay readable in the file until it is rewritten.
            for file in self.folder.rglob("*.sqlite"):
                with closing(sqlite3.connect(file)) as storage:
                    storage.execute("VACUUM")

    # Reading

    def search(
        self, user: str, query: str, kind: str, valid: bool | None = None, window: tuple[date, date] | None = None,
        limit: int = 40,
    ) -> list[Note]:  # fmt: skip
        """By words and by meaning. A `window` of time is a preference: what happened then moves up, nothing is lost."""
        everything = of(user, kind=kind, valid=valid)
        filters = [everything]
        if window:
            starts = Condition(key="from", range=models.Range(lte=seconds(window[1], end=True)))
            ends = Condition(key="to", range=models.Range(gte=seconds(window[0])))
            filters.append([*everything, starts, ends])
        corpus = models.SearchParams(idf=models.IdfCorpusParams(corpus=models.Filter(must=of(user, kind=kind))))
        dense = next(iter(self.meaning.query_embed(query))).tolist()
        sparse = models.SparseVector(**next(iter(self.words.query_embed(query))).as_object())
        lists = []
        for must in filters:
            chosen = models.Filter(must=must)
            lists.append(models.Prefetch(query=dense, using="meaning", limit=limit, filter=chosen))
            lists.append(models.Prefetch(query=sparse, using="words", limit=limit, filter=chosen, params=corpus))
        hits = self.db.query_points(
            NAME,
            prefetch=lists,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=models.Filter(must=of(user)),
            limit=limit,
        )
        return [note(str(hit.id), hit.payload) for hit in hits.points]

    def records(self, user: str, **fields) -> list[Note]:
        found, start = [], None
        while True:
            page, start = self.db.scroll(NAME, models.Filter(must=of(user, **fields)), limit=1000, offset=start)
            found += [(p.payload["at"], p.payload["place"], note(str(p.id), p.payload)) for p in page]
            if start is None:
                return [n for *_, n in sorted(found, key=lambda f: f[:2])]


def of(user: str, **fields) -> list:
    """The conditions every read begins with: whose memory it is."""
    if not user:
        raise ValueError("a search without a user would read everybody's memory")
    wanted = {"user": user} | {key: value for key, value in fields.items() if value is not None}
    return [Condition(key=key, match=Match(value=value)) for key, value in wanted.items()]


def note(name: str, payload: dict) -> Note:
    about = tuple(datetime.fromtimestamp(payload[key]).date() for key in ("from", "to")) if payload["dated"] else None
    return Note(
        name,
        payload["user"],
        payload["kind"],
        payload["text"],
        datetime.fromtimestamp(payload["at"]),
        tuple(payload["sources"]),
        payload["valid"],
        about,
    )


def cut(text: str, size: int) -> list[str]:
    """Pieces of at most `size` letters, ending at a line or a sentence where possible."""
    pieces, piece = [], ""
    for part in re.split(r"(?<=[.!?])\s+|(?<=\n)", text):
        while len(part) > size:
            part, rest = part[:size], part[size:]
            pieces += [piece] * bool(piece.strip()) + [part]
            piece, part = "", rest
        if len(piece) + len(part) > size:
            pieces.append(piece)
            piece = ""
        piece += ("" if not piece or piece.endswith("\n") else " ") + part
    return pieces + [piece] * bool(piece.strip())


VALUE = re.compile(
    r"\$?\d[\d,.:/%-]*|\b(?:" + "|".join(w for w in clock.WORDS) + r"|once|twice|every|daily|weekly|monthly)\b", re.I
)
NAMED = re.compile(r"(?<=[a-z,] )[A-Z][\w'&-]+")
CHANGED = re.compile(r"\b(?:now|no longer|anymore|instead|again|switched|changed|moved|updated|just)\b", re.I)


def values(text: str) -> set[str]:
    return {value.lower().rstrip(".,:-") for value in VALUE.findall(text)}


def names(text: str) -> set[str]:
    return set(NAMED.findall(text))


def says_something_else(new: str, old: str) -> bool:
    """Both name a number or a frequency and they differ, or the new one says that something changed and names another
    person, place or thing."""
    if values(new) and values(old):
        return not values(new) & values(old)
    return bool(CHANGED.search(new)) and bool(names(new) | names(old)) and names(new) != names(old)
