"""README.md = README.template.md + numbers from evals/results/*.json. None is typed by hand.

{{table:answers}} is replaced by the table a function below makes, {{value:first last}} by a number from `values`.
`--check` fails when README.md does not match the result files.
"""

import json
import re
import sys
from statistics import mean, median

from common import HERE
from review import corrected
from search import ROOMS, SHOWING
from summary import KINDS, chance, complete, load, of_kind, runs, share, smallest, verdicts

from agent_memory.arrange import WAYS
from agent_memory.store import SAME_TOPIC

TEMPLATE, README = HERE / "README.template.md", HERE.parent / "README.md"
ROOM = 2000
SAID = ("single-session-user", "multi-session", "temporal-reasoning", "knowledge-update")  # answers the user gave
BOTH = ("search", "timed")
PARTS = 6  # of the search measurement, each with its own server: Actions run 51717516951, slices 1/6 to 6/6


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def percent(value: float) -> str:
    return "–" if value != value else f"{value:.0f}%"


def rare(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def spread(values: list[float]) -> str:
    return f"{mean(values):.0f}% ({min(values):.0f}–{max(values):.0f})"


def answers(results: dict) -> str:
    rows = results["answers"]["rows"]
    asked, nothing = [r for r in rows.values() if r["kind"] != "no answer"], of_kind(rows, "no answer")
    lines = []
    for way in WAYS:
        read = median(run["tokens_in"] for r in rows.values() for run in r["ways"][way] if "tokens_in" in run)
        wrong, unknown = (mean(runs(asked, way, verdict)) for verdict in ("wrong", "not known"))
        invented = mean(sum(r["ways"][way][n]["verdict"] == "invented" for r in nothing) for n in range(3))
        lines.append(
            [
                WAYS[way],
                spread(runs(asked, way, "right")),
                percent(wrong),
                percent(unknown),
                f"{invented:.1f}",
                f"{read:.0f}",
            ]
        )
    head = [f"{len(asked)} questions, 3 runs", "right (lowest–highest run)", "wrong", '"I do not know"']
    return table([*head, f"invented, of {len(nothing)} without an answer", "tokens read"], lines)


def kinds(results: dict) -> str:
    rows = results["answers"]["rows"]
    asked = [kind for kind in KINDS if of_kind(rows, kind)]
    head = ["Right answers", *(f"{KINDS[kind]} ({len(of_kind(rows, kind))})" for kind in asked)]
    return table(
        head, [[WAYS[way], *(percent(share(verdicts(of_kind(rows, k), way, "right"))) for k in asked)] for way in WAYS]
    )


def wording(results: dict) -> str:
    """The second wording of the same question: one run, next to the three of the first."""
    rows = results["answers"]["rows"]
    asked, nothing = [r for r in rows.values() if r["kind"] != "no answer"], of_kind(rows, "no answer")
    lines = []
    for way in WAYS:
        cells = [spread(runs(asked, way, "right")), percent(runs(asked, f"{way}, quote", "right")[0])]
        cells.append(percent(runs(asked, f"{way}, quote", "wrong")[0]))
        lines.append([WAYS[way], *cells, sum(r["ways"][f"{way}, quote"][0]["verdict"] == "invented" for r in nothing)])
    head = ["Right answers", '"note the steps, then answer"', '"copy the note, then answer"', "wrong with the second"]
    return table([*head, f"invented with the second, of {len(nothing)}"], lines)


def tuning(results: dict) -> str:
    """What the wording was chosen from: right answers to the dev questions."""
    tried = results["wordings"]["models"]
    lines = [
        [f"{model}, {name}", *(counted[way].get("right", 0) for way in SHOWING if way in counted)]
        for model, wordings in tried.items()
        for name, counted in wordings.items()
    ]
    total = sum(next(iter(next(iter(tried.values())).values()))["search"].values())
    return table([f"Right, of {total} dev questions", *(WAYS[w] for w in ("search", "facts", "timed"))], lines)


def found(results: dict) -> str:
    rows = results["search"]["rows"]
    head = [
        f"The same in {ROOM:,} tokens",
        *(f"{name} ({len(of_kind(rows, kind))})" for kind, name in KINDS.items()),
    ]
    return table(
        head,
        [
            [WAYS[way], *(percent(share(complete(r, way, ROOM) for r in of_kind(rows, k))) for k in KINDS)]
            for way in SHOWING
        ],
    )


def rooms(results: dict) -> str:
    rows = of_kind(results["search"]["rows"], *SAID)
    head = [
        f"Every message that holds a part of the answer is in the context, itself or as a fact ({len(rows)} questions)",
        *(f"{room} tokens" for room in ROOMS),
    ]
    return table(
        head,
        [[WAYS[way], *(percent(share(complete(r, way, room) for r in rows)) for room in ROOMS)] for way in SHOWING],
    )


def changes(results: dict) -> str:
    rows = [r for r in of_kind(results["search"]["rows"], "knowledge-update") if "new_place" in r["ways"][0]]
    lines = []
    for where, note in (("ways", ""), ("shuffled", ", dates shuffled")):
        for n, way in enumerate(SHOWING):
            if way == "recent":
                continue
            shown = [r[where][n]["rooms"][str(ROOM)] for r in rows]
            first = [(r[where][n]["new_place"] or 1e9) < (r[where][n]["old_place"] or 1e9) for r in rows]
            cells = [sum(s["new"] for s in shown), sum(s["old_unmarked"] for s in shown), sum(first)]
            lines.append([WAYS[way] + note, *cells])
    head = [f"{len(rows)} questions about something that changed", "new value in the context"]
    return table([*head, "old value too, as if still true", "new one ranked first"], lines)


def forgetting(results: dict) -> str:
    rows = [r for r in results["search"]["rows"].values() if "forgotten" in r]
    states = {
        "before": lambda r: r["before_forgetting"],
        "the message and what was made from it": lambda r: r["forgotten"]["left"],
        "and whatever repeats it": lambda r: r["forgotten_everywhere"]["left"],
    }
    lines = [
        [name, *(sum(state(r)[way]["answer"] > 0 for r in rows) for way in SHOWING[1:])]
        for name, state in states.items()
    ]
    return table(
        [f"Forgotten ({len(rows)} questions): the context still says it", *(WAYS[w] for w in SHOWING[1:])], lines
    )


WRITERS = {"rules": "rules", "model": "the model", "mem0": "Mem0 with the same model"}


def writing(results: dict) -> str:
    rows = results["extract"]["rows"].values()
    talks, once = sum(r["conversations"] for r in rows), [r for r in rows if "answer kept" in r["write"]["rules"]]
    lines = []
    for name, title in WRITERS.items():
        w = [r["write"][name] for r in rows]
        facts = sum(x["facts"] for x in w)
        lines.append(
            [
                title,
                f"{facts / talks:.1f}",
                f"{sum(r['write'][name]['answer kept'] for r in once)} of {len(once)}",
                percent(100 * sum(x["with a number nobody said"] for x in w) / facts),
                " + ".join(f"{sum(x.get(key, 0) for x in w) / talks:,.0f}" for key in ("tokens_in", "tokens_out")),
                f"{sum(x['seconds'] for x in w) / talks:.1f} s",
            ]
        )
    head = [f"Facts written by ({talks} conversations)", "facts per conversation", "the answer is in a fact"]
    return table([*head, "facts with a number nobody said", "model tokens in + out", "time"], lines)


def small(results: dict) -> str:
    rows = results["extract"]["rows"]
    asked, nothing = [r for r in rows.values() if r["kind"] != "no answer"], of_kind(rows, "no answer")
    names = {
        "search": "search in the messages",
        "facts, rules": "facts by rules",
        "timed, rules": "facts by rules, dates count",
        "facts, model": "facts by the model",
        "timed, model": "facts by the model, dates count",
        "mem0": "Mem0",
    }
    lines = []
    for way, title in names.items():
        reached = share(r["rooms"][way][str(ROOM)] == r["evidence"] for r in asked)
        invented = mean(sum(r["ways"][way][n]["verdict"] == "invented" for r in nothing) for n in range(3))
        cells = [
            percent(reached),
            spread(runs(asked, way, "right")),
            percent(mean(runs(asked, way, "wrong"))),
            f"{invented:.1f}",
        ]
        lines.append([title, *cells])
    head = [f"{len(asked)} questions, short histories", "the right conversations are in the context", "right"]
    return table([*head, "wrong", f"invented, of {len(nothing)}"], lines)


def cost(results: dict) -> str:
    rows = results["search"]["rows"].values()

    def size(kind: str) -> str:  # 384 numbers of 4 bytes, and the text
        return f"{mean(r[kind]['records'] * 384 * 4 + r[kind]['letters'] for r in rows) / 1e6:.1f} MB"

    lines = [
        [
            "all messages",
            *(f"{mean(r['message'][x] for r in rows):,.0f}" for x in ("records", "letters")),
            size("message"),
        ],
        ["facts by rules", *(f"{mean(r['fact'][x] for r in rows):,.0f}" for x in ("records", "letters")), size("fact")],
    ]
    return table(["Stored for one user", "records", "letters", "text and vectors"], lines)


TABLES = {
    f.__name__: f for f in (answers, kinds, wording, tuning, found, rooms, changes, forgetting, writing, small, cost)
}


def values(results: dict) -> dict:
    """Single numbers for the text."""
    out = {}
    if "answers" in results:
        rows = results["answers"]["rows"]
        asked = [r for r in rows.values() if r["kind"] != "no answer"]
        for one, other in (("search", "facts"), ("search", "timed"), ("facts", "timed")):
            pair = [verdicts(asked, way, "right") for way in (one, other)]
            out[f"chance {one} {other}"] = rare(chance(*pair))
        dated = of_kind(rows, "temporal-reasoning", "knowledge-update")
        for way in ("facts", "timed"):
            pair = [verdicts(dated, name, "right") for name in (way, f"{way}, dates shuffled")]
            out[f"dated {way}"], out[f"dated {way} shuffled"] = (percent(share(one)) for one in pair)
            out[f"chance shuffled {way}"] = rare(chance(*pair))
        out["dated"] = len(dated)
        out["model"] = results["answers"]["model"]
        out["asked"], out["not graded"] = len(asked), len(results["search"]["rows"]) - len(rows)
        for way in SHOWING:
            out[f"right {way}"] = percent(share(verdicts(asked, way, "right")))
            out[f"read {way}"] = (
                f"{median(run['tokens_in'] for r in asked for run in r['ways'][way] if 'tokens_in' in run):,.0f}"
            )
        own = [r for r in asked if r["kind"] != "single-session-assistant"]
        out["own"] = len(own)
        for way in ("search", "facts", "timed"):
            out[f"own {way}"] = percent(share(verdicts(own, way, "right")))
            out[f"chance own {way}"] = rare(chance(verdicts(own, "search", "right"), verdicts(own, way, "right")))
        changed = of_kind(rows, "knowledge-update")
        out["chance changed"] = rare(chance(verdicts(changed, "search", "right"), verdicts(changed, "timed", "right")))
        for way in ("search", "timed"):
            first = [mean(run.get("by code", run["verdict"]) == "right" for run in r["ways"][way]) for r in asked]
            out[f"by code {way}"] = percent(share(first))
    if "search" in results:
        rows = results["search"]["rows"]
        looks = [w for r in rows.values() for where in ("ways", "shuffled") for w in r.get(where, [])]
        out["users"], out["searches"], out["foreign"] = len(rows), len(looks), sum(w["foreign"] for w in looks)
        out["listed"] = sum(w["way"] == "recent" for w in looks)
        ids = json.loads((HERE / "selection.json").read_text("utf-8"))["test"]
        out["collections"], out["users together"] = PARTS, max(len(ids[n::PARTS]) for n in range(PARTS))
        out["emptied"] = sum(r["emptied"] for r in rows.values())
        said = of_kind(rows, *SAID)
        reached = {way: share(complete(r, way, ROOMS[-1]) for r in said) for way in BOTH}
        out["reached"], out["room search"] = percent(reached["search"]), f"{ROOMS[-1]:,}"
        enough = smallest(said, "timed", reached["search"], ROOMS)
        out["room timed"], out["saved"] = f"{enough:,}", f"{ROOMS[-1] - enough:,}"
        out["search ms"] = f"{1000 * median(w['seconds'] for w in looks if w['way'] != 'recent'):.0f}"
        out["conversations"] = f"{median(r['conversations'] for r in rows.values()):.0f}"
        out["days"] = f"{median(r['days'] for r in rows.values()):.0f}"
        out["write seconds"] = f"{mean(r['write']['seconds'] for r in rows.values()):.0f}"
        changed = [r for r in of_kind(rows, "knowledge-update") if "new_place" in r["ways"][0]]
        facts = SHOWING.index("facts")
        out["changed"] = len(changed)
        out["closed"] = sum(not r["ways"][facts]["rooms"][str(ROOM)]["old_unmarked"] for r in changed)
        forgot = [r for r in rows.values() if "forgotten" in r]
        out["forgotten"] = len(forgot)
        out["forgotten sources"] = sum(
            left["sources"]
            for r in forgot
            for n in ("forgotten", "forgotten_everywhere")
            for left in r[n]["left"].values()
        )
        for name in ("forgotten", "forgotten_everywhere"):
            out[f"{name} messages"] = f"{mean(r[name]['removed']['messages'] for r in forgot):.1f}"
    if "limits" in results:
        tried = results["limits"]["same_topic"][str(SAME_TOPIC)]
        out["dev changed"], out["dev closed"] = tried["updates"], tried["old value closed"]
    if "extract" in results:
        rows = results["extract"]["rows"].values()
        out["mem0 deleted"], out["mem0 kept"], out["mem0 found"] = (
            sum(r["mem0 forgets"][key] for r in rows) for key in ("deleted", "still in its history", "still found")
        )
        talks = sum(r["conversations"] for r in rows)
        for name in ("model", "mem0"):  # tokens for writing down one user's conversations
            spent = sum(r["write"][name][key] for r in rows for key in ("tokens_in", "tokens_out")) / talks
            out[f"writing {name}"] = spent * mean(r["conversations"] for r in results["search"]["rows"].values())
        # The memory finds in a smaller room what the plain search finds in the largest: that many tokens are saved.
        for name in ("model", "mem0"):
            out[f"pays after {name}"] = f"{out[f'writing {name}'] / (ROOMS[-1] - enough):,.0f}"
        for name in ("model", "mem0"):
            out[f"writing {name}"] = f"{out[f'writing {name}']:,.0f}"
        out["foreign extract"] = sum(sum(r["foreign"].values()) for r in rows)
        asked = [r for r in results["extract"]["rows"].values() if r["kind"] != "no answer"]
        out["small asked"], out["small conversations"] = len(asked), f"{mean(r['conversations'] for r in rows):.0f}"
        for way in ("facts, rules", "facts, model", "mem0"):
            out[f"small {way}"] = percent(share(verdicts(asked, way, "right")))
            out[f"chance small {way}"] = rare(chance(verdicts(asked, "search", "right"), verdicts(asked, way, "right")))
        for name in WRITERS:
            out[f"talk seconds {name}"] = f"{sum(r['write'][name]['seconds'] for r in rows) / talks:.0f}"
    if "answers" in results and "extract" in results:
        out |= check(results)
    return out


def check(results: dict) -> dict:
    """How much was read by hand, and what it changed."""
    asked = [r for name in ("answers", "extract") for r in results[name]["rows"].values()]
    given = [[run for runs in r["ways"].values() for run in runs] for r in asked]
    every = [run for runs in given for run in runs]
    return {
        "answers": f"{len(every):,}",
        "broken off": sum("error" in run for run in every),
        "read by hand": sum(len({run["answer"] for run in runs if run.get("answer")}) for runs in given),
        "verdicts changed": sum(run["verdict"] != run.get("by code", run["verdict"]) for run in every),
    }


def render(template: str, results: dict) -> str:
    numbers = values(results)

    def value(match: re.Match) -> str:
        kind, _, name = match[1].partition(":")
        return TABLES[name](results) if kind == "table" else str(numbers[name])

    return re.sub(r"\{\{(.+?)\}\}", value, template)


def main() -> None:
    results = {name: load(f"test_{name}") for name in ("answers", "search", "extract")}
    for name in ("answers", "extract"):
        results[name] = corrected(results[name])
    results |= {"wordings": load("dev_wordings"), "limits": load("dev_limits")}
    text = render(TEMPLATE.read_text("utf-8"), results)
    if "--check" not in sys.argv:
        README.write_text(text, "utf-8")
    elif README.read_text("utf-8") != text:
        sys.exit("README.md does not match the results: run `uv run python evals/render_readme.py`")


if __name__ == "__main__":
    main()
