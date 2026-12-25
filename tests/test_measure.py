"""The measuring scripts themselves: a mistake there would look like a result."""

from datetime import datetime

import extract
import review
import search
from conftest import talk

from agent_memory.data import Conversation, Message, Question

SAID = [("2023-05-01", 500), ("2023-05-20", 600)]


def example() -> Question:
    history = [
        Conversation(
            f"q/{n}-c",
            datetime.fromisoformat(day),
            [Message(f"q/{n}-c/0", "user", f"I now have {x} followers on Instagram.", True)],
        )
        for n, (day, x) in enumerate(SAID)
    ]
    other = talk("q/9-o", "2023-05-07", "I like tea a lot.")
    question = "How many followers do I have on Instagram?"
    return Question(
        "q", "knowledge-update", question, datetime(2023, 6, 1), "600", [c.id for c in history], [*history, other]
    )


def test_evidence_places_and_the_replaced_value(memory, monkeypatch):
    monkeypatch.setitem(search.OLD, "q", ["500 followers"])
    q = example()
    cost = search.write(memory, "q", q)
    assert cost["replaced"] == 1 and search.evidence(q) == {"q/0-c/0", "q/1-c/0"}
    plain, facts = search.look(memory, "q", q, "search"), search.look(memory, "q", q, "facts")
    assert plain["rooms"][2000]["old"] and plain["rooms"][2000]["new"] and plain["rooms"][2000]["conversations"] == 2
    assert facts["rooms"][2000] | {"tokens": 0} == {
        "tokens": 0, "conversations": 1, "messages": 1, "new": True, "old": False, "old_unmarked": False,
    }  # fmt: skip
    assert facts["new_place"] == 1 and facts["old_place"] is None and plain["foreign"] == 0


def test_shuffled_dates_are_the_same_dates():
    q = example()
    other = search.shuffled(q)
    assert sorted(c.at for c in other.history) == [c.at for c in sorted(q.history, key=lambda c: c.at)]
    assert {c.id for c in other.history} == {c.id for c in q.history}
    assert {c.id: c.at for c in other.history} != {c.id: c.at for c in q.history}  # and somebody else has them now


def test_what_is_still_said_after_forgetting(memory):
    q = example()
    search.write(memory, "q", q)
    assert search.still_said(memory, "q", q)["search"] == {"sources": 2, "answer": 1}
    memory.forget("q", search.evidence(q))
    assert search.still_said(memory, "q", q)["search"] == {"sources": 0, "answer": 0}


def test_numbers_that_nobody_said():
    c = talk("c", "2023-05-20", "Yesterday I paid $40 for two lamps.")
    assert not extract.unsupported("The user paid $40 for two lamps on May 19, 2023.", c)
    assert extract.unsupported("The user paid $45 for two lamps.", c) == {"$45"}


def test_the_small_histories_keep_the_evidence():
    q = example()
    assert {c.id for c in extract.small(q).history} >= set(q.evidence)


def test_a_correction_holds_for_every_arrangement(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "FILE", tmp_path / "corrections.json")
    review.FILE.write_text('{"verdicts": {"q": {"Increased": "right"}}}')
    runs = {way: [{"verdict": "wrong", "answer": "Increased"}] for way in ("search", "facts")}
    other = [{"verdict": "wrong", "answer": "Decreased"}, {"verdict": "wrong", "error": "too long"}]
    ways = review.corrected({"rows": {"q": {"ways": runs | {"timed": other}}}})["rows"]["q"]["ways"]
    assert [run["verdict"] for runs in ways.values() for run in runs] == ["right", "right", "wrong", "wrong"]
    assert ways["search"][0]["by code"] == "wrong"
