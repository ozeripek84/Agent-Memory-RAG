"""Join the slices of a measurement and count: uv run python evals/summary.py test

The slices (evals/results/test_answers_1of4.json ...) become one file per measurement with one line per question. All
counting for the README happens in the functions below, from these files.
"""

import json
import random
import re
import sys
from collections.abc import Callable, Iterable
from statistics import mean

from common import RESULTS

KINDS = {
    "single-session-user": "said by the user",
    "single-session-assistant": "said by the assistant",
    "multi-session": "put together from several",
    "temporal-reasoning": "about time",
    "knowledge-update": "changed later",
    "single-session-preference": "about taste",
}


def join(part: str) -> None:
    groups: dict[str, list] = {}
    for path in RESULTS.glob(f"{part}_*of*.json"):
        groups.setdefault(re.sub(r"_\d+of\d+$", "", path.stem), []).append(path)
    for name, paths in groups.items():
        parts = [json.loads(path.read_text("utf-8")) for path in paths]
        expected = int(paths[0].stem.rpartition("of")[2])
        assert len(paths) == expected, f"{name}: {len(paths)} of {expected} slices"
        rows = {i: row for one in parts for i, row in one.pop("rows").items()}
        assert all(one == parts[0] for one in parts), f"{name}: slices were measured with different settings"
        lines = ",\n".join(f"{json.dumps(i)}: {json.dumps(rows[i], ensure_ascii=False)}" for i in sorted(rows))
        head = json.dumps(parts[0], ensure_ascii=False)[1:-1]
        (RESULTS / f"{name}.json").write_text(
            "{" + (head + ", " if head else "") + '"rows": {\n' + lines + "\n}}\n", "utf-8"
        )
        for path in paths:
            path.unlink()
        print(name, len(rows), "questions")


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text("utf-8"))


def share(values: Iterable[float]) -> float:
    """In percent."""
    values = list(values)
    return 100 * mean(values) if values else float("nan")


def verdicts(rows: Iterable[dict], way: str, verdict: str) -> list[float]:
    """Per question: in which part of the runs the answer was this."""
    return [mean(run["verdict"] == verdict for run in row["ways"][way]) for row in rows]


def runs(rows: Iterable[dict], way: str, verdict: str) -> list[float]:
    """Per run, over all questions, in percent."""
    rows = list(rows)
    return [share(row["ways"][way][n]["verdict"] == verdict for row in rows) for n in range(len(rows[0]["ways"][way]))]


def chance(one: list[float], other: list[float], rounds: int = 20_000) -> float:
    """Paired permutation test: how often would the difference be this large if the two ways were equally good?"""
    differences = [a - b for a, b in zip(one, other, strict=True) if a != b]
    if not differences:
        return 1.0
    seen, dice = abs(sum(differences)), random.Random(1)
    hits = sum(abs(sum(d if dice.random() < 0.5 else -d for d in differences)) >= seen - 1e-9 for _ in range(rounds))
    return (hits + 1) / (rounds + 1)


def of_kind(rows: dict, *kinds: str) -> list[dict]:
    return [row for row in rows.values() if row["kind"] in kinds]


def complete(row: dict, way: str, room: int, where: str = "ways") -> bool:
    """Is every message with a part of the answer in the context, itself or as a fact made from it?"""
    found = next(w for w in row[where] if w["way"] == way)
    return found["rooms"][str(room)]["messages"] >= row["messages"]


def smallest(rows: list[dict], way: str, goal: float, rooms: Iterable[int], count: Callable = complete) -> int | None:
    """The smallest room for text in which this way reaches a share of questions with everything found."""
    return next((room for room in rooms if share(count(row, way, room) for row in rows) >= goal), None)


if __name__ == "__main__":
    join(sys.argv[1])
