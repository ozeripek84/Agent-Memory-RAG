"""List every different answer for checking by hand, without saying which arrangement gave it.

    uv run python evals/review.py answers > to_check.txt

The code that grades makes mistakes: it calls "Increased" wrong when "You increased the limit (from one cup to two
cups)" is expected. What the check finds goes into corrections.json, per question and answer. So a correction holds for
every arrangement that gave this answer, and the file with the results keeps what the code had said.
"""

import json
import sys

from common import HERE, RESULTS

FILE = HERE / "corrections.json"


def corrected(results: dict) -> dict:
    """The same results with the verdicts of the check; `by code` keeps the first verdict."""
    changes = json.loads(FILE.read_text("utf-8"))["verdicts"]
    for i, row in results["rows"].items():
        for run in (run for runs in row.get("ways", {}).values() for run in runs):
            run["by code"] = run["verdict"]
            run["verdict"] = changes.get(i, {}).get(run.get("answer"), run["verdict"])
    return results


def main() -> None:
    rows = json.loads((RESULTS / f"test_{sys.argv[1]}.json").read_text("utf-8"))["rows"]
    for i, row in rows.items():
        said = {(run["answer"], run["verdict"]) for runs in row["ways"].values() for run in runs if run.get("answer")}
        print(f"\n{i} | {row['question']} | expected: {row['expected']}")
        for answer, verdict in sorted(said):
            print(f"  {verdict}: {answer}")


if __name__ == "__main__":
    main()
