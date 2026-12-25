import sys

import pytest

from agent_memory import cli, config

pytestmark = pytest.mark.skipif(bool(config.QDRANT_URL), reason="it would share the collection of the other tests")


def test_say_look_and_forget(monkeypatch, tmp_path, fakes, capsys):
    monkeypatch.setattr(config, "CACHE", tmp_path)

    def call(*words: str) -> str:
        monkeypatch.setattr(sys, "argv", ["agent-memory", *words])
        cli.main()
        return capsys.readouterr().out

    assert "2026-05-01  I have 500 followers on Instagram." in call(
        "--date", "2026-05-01", "say", "I have 500 followers on Instagram."
    )
    call("--date", "2026-05-20", "say", "I have 600 followers on Instagram.")
    listed = call("facts")
    assert "no longer true: I have 500" in listed
    question = "How many followers do I have on Instagram?"
    assert "600" in call("look", question) and "500" not in call("look", question)
    message = listed.splitlines()[1].rpartition("(")[2].rstrip(")")
    assert "'facts': 2" in call("forget", message)  # with the older number, which is about the same thing
    assert call("facts") == "" and call("--user", "ben", "look", question) == "nothing\n"
