from datetime import datetime

import pytest
from conftest import FakeModel, talk

from agent_memory import config
from agent_memory.arrange import WAYS, notes, text
from agent_memory.extract import ByModel, by_rules

AT = datetime(2023, 6, 1, 12)


def test_facts_by_rules():
    said = (
        "Can you recommend a good bank? By the way, I got pre-approved for $350,000 from Wells Fargo.",
        "Sure! I always tell my friends to compare a few.",  # what the assistant says about itself is no fact
        "Thanks, that helps. What is the best way to pay? Remember when I went to Dr. Smith? She moved to Chicago.",
    )
    assert by_rules(talk("c", "2023-05-01", *said)) == [
        (("c/0",), "By the way, I got pre-approved for $350,000 from Wells Fargo."),
        (("c/2",), "Remember when I went to Dr. Smith?"),
        (("c/2",), "Remember when I went to Dr. Smith? She moved to Chicago."),
    ]


def test_nobody_reads_the_memory_of_another(memory):
    memory.remember("anna", talk("a", "2023-05-01", "My sister lives in Oslo.", "Nice."))
    memory.remember("ben", talk("b", "2023-05-01", "My sister lives in Lima.", "Nice."))
    for way in WAYS:
        for user in ("anna", "ben"):
            found = notes(memory, user, "Where does my sister live?", AT, way)
            assert {n.user for n in found} <= {user} and (found or way == "none")
    assert notes(memory, "carl", "Where does my sister live?", AT, "search") == []
    with pytest.raises(ValueError):
        memory.search("", "Where does my sister live?", "message")


def test_records_of_others_do_not_change_the_order(memory):
    """The weight of a word is counted over the records of one user."""
    memory.remember("anna", talk("a", "2023-05-01", "I have a red bike. I have a blue boat. I have a green boat."))
    before = [n.text for n in memory.search("anna", "red boat", "fact")]
    for n in range(8):
        memory.remember(f"u{n}", talk(f"o{n}", "2023-05-01", "I have a red hat. I have a red pen. I have a red cup."))
    assert [n.text for n in memory.search("anna", "red boat", "fact")] == before


@pytest.mark.skipif(not config.QDRANT_URL, reason="only a server can refuse")
def test_the_server_refuses_a_search_without_a_user(memory):
    from qdrant_client.http.exceptions import UnexpectedResponse

    memory.remember("anna", talk("a", "2023-05-01", "My sister lives in Oslo."))
    with pytest.raises(UnexpectedResponse, match="tenant"):
        memory.db.scroll("memory")


def followers(memory, *days):
    for day, number in days:
        memory.remember("anna", talk(f"c{number}", day, f"I now have {number} followers on Instagram.", "Great!"))


def test_a_new_fact_replaces_the_old_one(memory):
    followers(memory, ("2023-05-01", 500), ("2023-05-20", 600))
    question = "How many followers do I have on Instagram?"
    assert [n.text for n in notes(memory, "anna", question, AT, "facts")] == ["I now have 600 followers on Instagram."]
    plain = [n.text for n in notes(memory, "anna", question, AT, "search")]
    assert sum("followers" in t for t in plain) == 2  # plain search shows both numbers
    past = notes(memory, "anna", "How many followers did I have before?", AT, "timed")
    assert [n.valid for n in past] == [False, True]
    assert "no longer true" in text(past, "timed", AT).split("\n")[0]


def test_a_conversation_that_arrives_late_does_not_replace_newer_facts(memory):
    followers(memory, ("2023-05-20", 600), ("2023-05-01", 500))
    assert [n.valid for n in memory.records("anna", kind="fact")] == [False, True]


def test_different_things_are_not_replaced(memory):
    memory.remember("anna", talk("a", "2023-05-01", "I bought a lamp for $20."))
    memory.remember("anna", talk("b", "2023-05-02", "My brother runs 5 miles on Sundays."))
    memory.remember("anna", talk("c", "2023-05-03", "On holiday near Lisbon we walked 9 miles along the coast."))
    assert all(n.valid for n in memory.records("anna", kind="fact"))


def test_time_in_the_question_counts(memory):
    memory.remember("anna", talk("a", "2023-05-18", "I planted 12 tomatoes in the garden today."))
    memory.remember("anna", talk("b", "2023-03-02", "I planted roses in the garden today."))
    found = notes(memory, "anna", "What did I plant in the garden two weeks ago?", AT, "timed", room=30)
    assert [n.text for n in found] == ["I planted 12 tomatoes in the garden today."]
    assert ", 14 days before the question" in text(found, "timed", AT)


def test_every_way_keeps_to_the_same_room(memory):
    for n in range(12):
        memory.remember(
            "anna", talk(f"c{n}", f"2023-05-{n + 1:02}", f"I like the song number {n} a lot. " * 5, "Ok. " * 50)
        )
    for way in ("recent", "search", "facts", "timed"):
        found = notes(memory, "anna", "Which song do I like?", AT, way, room=120)
        assert found and len(text(found, way, AT)) / 4 <= 120
    recent = notes(memory, "anna", "Which song do I like?", AT, "recent", room=120)
    assert recent[-1].at.day == 12 and recent == sorted(recent, key=lambda n: n.at)


def test_facts_by_a_model(memory):
    model = FakeModel({"facts": ["The user has a dog named Rex.", " "]})
    extract = ByModel(model)
    facts = extract(talk("c", "2023-05-01", "This is Rex, my dog.", "Hello Rex!", "He is 4."))
    assert facts == [(("c/0", "c/2"), "The user has a dog named Rex.")]
    assert "Hello Rex" not in model.asked[0] and (extract.tokens_in, extract.tokens_out) == (100, 10)
