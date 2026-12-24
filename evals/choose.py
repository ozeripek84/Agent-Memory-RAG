"""Choose the questions, once, before anything is measured: uv run python evals/choose.py

Questions of every kind, drawn by a fixed rule (the order of the hash of their id). `dev` is for trying things, `test`
is measured. The first four questions of every kind were read while getting to know the data; they can only be in `dev`.
"""

import hashlib
import json
from pathlib import Path

from agent_memory.data import download, stream

SIZES = {  # kind: (dev, test)
    "knowledge-update": (12, 40),
    "multi-session": (10, 36),
    "temporal-reasoning": (12, 40),
    "single-session-user": (6, 24),
    "single-session-assistant": (5, 20),
    "single-session-preference": (5, 16),
    "no answer": (10, 20),
}


def main() -> None:
    by_kind: dict[str, list[str]] = {kind: [] for kind in SIZES}
    seen: dict[tuple, int] = {}
    read = set()
    for raw in stream(download("longmemeval_oracle.json")):
        name, unanswerable = raw["question_id"], raw["question_id"].endswith("_abs")
        by_kind["no answer" if unanswerable else raw["question_type"]].append(name)
        group = (raw["question_type"], unanswerable)
        seen[group] = seen.get(group, 0) + 1
        if seen[group] <= 4:
            read.add(name)
    chosen: dict[str, list[str]] = {"dev": [], "test": []}
    for kind, names in by_kind.items():
        dev, test = SIZES[kind]
        order = sorted(names, key=lambda name: hashlib.sha256(name.encode()).hexdigest())
        fresh = [name for name in order if name not in read]
        chosen["test"] += fresh[:test]
        chosen["dev"] += ([name for name in order if name in read] + fresh[test:])[:dev]
    body = {"rule": " ".join(__doc__.split("\n\n")[1].split()), **chosen}
    (Path(__file__).parent / "selection.json").write_text(json.dumps(body, indent=1) + "\n", "utf-8")
    print({part: len(names) for part, names in chosen.items()}, "read:", len(read))


if __name__ == "__main__":
    main()
