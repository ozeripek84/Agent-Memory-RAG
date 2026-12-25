""" "Forget that": the message, the facts, the vectors, the answers, and the words in the files."""

import json
from datetime import datetime

import pytest
from conftest import FakeModel, talk

from agent_memory import config
from agent_memory.answer import Assistant
from agent_memory.arrange import WAYS, notes
from agent_memory.extract import ByModel

AT = datetime(2023, 6, 1, 12)
QUESTION = "Which clinic treats my asthma?"


def fill(memory):
    memory.remember(
        "anna",
        talk(
            "a",
            "2023-05-01",
            "I got my asthma treated at the Larkhill clinic.",
            "Larkhill is a good clinic.",
            "I like tea.",
        ),
    )
    memory.remember("anna", talk("b", "2023-05-09", "By the way, I got my asthma checked at the Larkhill clinic."))
    memory.remember("ben", talk("c", "2023-05-09", "I got my asthma treated at the Larkhill clinic."))


def says(memory, user: str, word: str) -> int:
    return sum(word in n.text for way in WAYS for n in notes(memory, user, QUESTION, AT, way))


def test_a_message_and_its_facts(memory):
    fill(memory)
    assert memory.forget("anna", {"a/0"}) == {"messages": 1, "records": 1, "facts": 1}
    left = [n.text for n in memory.records("anna")]
    assert not any("treated" in t for t in left) and any("tea" in t for t in left)
    assert says(memory, "anna", "Larkhill") > 0  # the reply and another conversation still say it


def test_everywhere(memory):
    fill(memory)
    memory.forget("anna", {"a/0"}, everywhere=True)
    assert says(memory, "anna", "Larkhill") == 0 and any("tea" in n.text for n in memory.records("anna"))
    assert says(memory, "ben", "Larkhill") > 0  # what Ben said stays


def test_a_fact_from_two_messages_goes_with_either(memory):
    said = ("I got a letter from my friend Rachel.", "How nice!", "She moved to Chicago.")
    memory.remember("anna", talk("a", "2023-05-01", *said))
    memory.forget("anna", {"a/0"})
    assert not any("Rachel" in n.text for n in memory.records("anna"))


def test_facts_of_a_model_are_read_again_without_the_message(tmp_path, memory):
    model = FakeModel({"facts": ["The user is ill.", "The user likes tea."]}, {"facts": ["The user likes tea."]})
    memory.extract = ByModel(model)
    memory.remember("anna", talk("a", "2023-05-01", "I am ill.", "Oh no!", "I like tea."))
    memory.forget("anna", {"a/0"})
    assert [n.text for n in memory.records("anna", kind="fact")] == ["The user likes tea."]
    assert "ill" not in model.asked[1].split() and "tea" in model.asked[1]


def test_an_answer_is_kept_for_one_day(memory, tmp_path):
    model = FakeModel({"steps": "", "answer": "9 days ago"}, {"steps": "", "answer": "10 days ago"})
    assistant = Assistant(memory, model, tmp_path / "assistant")
    for day, expected in ((1, "9 days ago"), (1, "9 days ago"), (2, "10 days ago")):
        assert assistant.ask("anna", "How long ago did I meet Emma?", datetime(2023, 6, day)).text == expected
    assert len(model.asked) == 2


def test_something_new_makes_kept_answers_old(memory, tmp_path):
    model = FakeModel({"steps": "", "answer": "Oslo"}, {"steps": "", "answer": "Lima"})
    assistant = Assistant(memory, model, tmp_path / "assistant")
    for n, city in enumerate(("Oslo", "Lima")):
        assistant.remember("anna", talk(f"c{n}", f"2023-05-0{n + 1}", f"I now live in {city}."))
        assert assistant.ask("anna", "Where do I live?", AT).text == city


def test_answers_files_and_the_log(memory, tmp_path):
    fill(memory)
    said = {"steps": "the Larkhill clinic", "answer": "Larkhill"}
    unknown = {"steps": "", "answer": "Unknown."}
    model = FakeModel(said, said, unknown)
    assistant = Assistant(memory, model, tmp_path / "assistant")
    assert assistant.ask("anna", QUESTION, AT).text == "Larkhill"
    assert assistant.ask("anna", QUESTION, AT).kept and len(model.asked) == 1
    assert not assistant.ask("ben", QUESTION, AT).kept  # an answer belongs to one user
    assert b"Larkhill" in assistant.answers.read_bytes()
    assistant.drop_answers("ben")
    entry = assistant.forget("anna", {"a/0"})
    assert (entry["answers"], entry["facts"]) == (1, 2)
    assert not assistant.ask("anna", QUESTION, AT).known and "Larkhill" not in model.asked[2]
    assert b"Larkhill" not in assistant.answers.read_bytes()
    assert "Larkhill" not in assistant.log.read_text() and "anna" not in assistant.log.read_text()
    assert json.loads(assistant.log.read_text())["messages"] == 3


@pytest.mark.skipif(bool(config.QDRANT_URL), reason="the files of a server are not on this computer")
def test_the_words_are_gone_from_the_files(memory, tmp_path):
    memory.remember("anna", talk("a", "2023-05-01", "I got my asthma treated at the Larkhill clinic."))
    memory.remember("anna", talk("b", "2023-05-02", "I like tea."))

    def in_files(word: bytes) -> bool:
        return any(word in file.read_bytes() for file in tmp_path.rglob("*") if file.is_file())

    assert in_files(b"Larkhill")
    memory.forget("anna", {"a/0"})
    assert not in_files(b"Larkhill") and in_files(b"tea")
