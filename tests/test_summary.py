import json

import pytest
import summary


def row(kind: str, **ways: list[str]) -> dict:
    return {"kind": kind, "ways": {way: [{"verdict": v} for v in said] for way, said in ways.items()}}


def test_counting():
    rows = {
        "a": row("x", one=["right", "wrong"]),
        "b": row("x", one=["right", "right"]),
        "c": row("y", one=["wrong"] * 2),
    }
    assert summary.verdicts(summary.of_kind(rows, "x"), "one", "right") == [0.5, 1.0]
    assert summary.runs(summary.of_kind(rows, "x"), "one", "right") == [100, 50]


def test_chance():
    assert summary.chance([1, 1, 0], [1, 1, 0]) == 1
    assert summary.chance([1] * 12, [0] * 12) < 0.01  # 12 of 12 questions better: 2 in 4096
    assert summary.chance([1, 0, 1], [0, 1, 0]) > 0.5


def test_join(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RESULTS", tmp_path)
    for n, name in ((1, "a"), (2, "b")):
        (tmp_path / f"test_answers_{n}of2.json").write_text(json.dumps({"model": "m", "rows": {name: {"kind": "ü"}}}))
    summary.join("test")
    assert summary.load("test_answers") == {"model": "m", "rows": {"a": {"kind": "ü"}, "b": {"kind": "ü"}}}
    assert [p.name for p in tmp_path.iterdir()] == ["test_answers.json"]
    (tmp_path / "test_search_1of2.json").write_text('{"rows": {}}')
    with pytest.raises(AssertionError, match="1 of 2"):
        summary.join("test")
