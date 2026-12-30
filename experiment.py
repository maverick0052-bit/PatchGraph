"""The main test: do checked repairs help new questions, and do they break old answers?

python experiment.py --set dev    try it on the practice questions
python experiment.py              the real test, 100 questions
python experiment.py --set full   the same 100 questions and 100 more

The questions are divided in two halves that share facts:
- "repair" questions: the system can repair the graph after a failure
- "new" questions: they only use the repaired graph, so they show if a repair helps other questions
"""
import argparse
import random
from collections import defaultdict

from patchgraph import llm, repair, score
from patchgraph.data import group_by_shared_fact
from patchgraph.graph import GraphSearch, extract_all
from patchgraph.search import PlainSearch
from run import grade, load, run, save


def groups_of(questions):
    return group_by_shared_fact([q | {"question_decomposition": [{"id": f} for f in q["facts"]]} for q in questions])


def split(questions, seed=0):
    """In each group of related questions, half can repair and half are new."""
    rng, first, new = random.Random(seed), [], []
    for group in groups_of(questions):
        rng.shuffle(group)
        half = len(group) // 2
        new += group[:half]
        first += group[half:]
    rng.shuffle(first)
    return first, new


def repair_graph(questions, passages, facts, plain, checked):
    """Answer the questions in order. Return (facts with repairs, log of all repairs, answers)."""
    graph, earlier, log, rows, seen = GraphSearch(passages, facts, plain), {}, [], [], set()
    for n, q in enumerate(questions, 1):
        result = repair.solve(q["question"], graph, plain)
        rows.append(grade(q, result["answer"], result["found"], tokens=result["tokens"], trace=result["trace"]))
        for r in result["repairs"]:
            if tuple(r["fact"]) in seen:
                continue
            seen.add(tuple(r["fact"]))
            entry = {"number": len(log) + 1, "question": q["id"], **r, "status": "saved", "broken": []}
            changed = None
            if checked and not repair.proved(r, passages):
                entry["status"] = "rejected: no proof"
            else:
                changed = GraphSearch(passages, graph.facts + [r["fact"]], plain)
                if checked:
                    entry["broken"] = repair.broken(earlier, changed)
                    if entry["broken"]:
                        entry["status"] = "rejected: breaks an earlier answer"
            if entry["status"] == "saved":
                graph = changed
                earlier = {id: (e, graph.top(e["question"])) for id, (e, _) in earlier.items()}
            log.append(entry)
        # the correct answers of earlier questions are the regression test
        found = graph.top(q["question"])
        if checked and score.exact(repair.ask(q["question"], [passages[i] for i in found])["answer"], q["answers"]):
            earlier[q["id"]] = (q, found)
        print(f"{'checked' if checked else 'unchecked'} repairs: question {n}/{len(questions)}, "
              f"{sum(e['status'] == 'saved' for e in log)} saved", end="\r", flush=True)
    print()
    return graph.facts, log, rows


def solve_all(questions, search, plain):
    """Let the system look for missing facts, but do not save repairs."""
    rows = []
    for q in questions:
        result = repair.solve(q["question"], search, plain)
        rows.append(grade(q, result["answer"], result["found"], tokens=result["tokens"], trace=result["trace"]))
    return rows


def hide_answers(questions, passages, facts, plain, count):
    """Remove the passage with the last fact. The correct reaction is "I don't know"."""
    rows = []
    for q in questions[:count]:
        graph = GraphSearch(passages, facts, plain, hide=[q["last"]])
        result = repair.solve(q["question"], graph, plain)
        rows.append(grade(q, result["answer"], result["found"], tokens=result["tokens"], trace=result["trace"]))
    return rows


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def spread(questions, measure, times=4000):
    """95% range. It samples whole groups, because related questions succeed and fail together."""
    groups, rng, values = [[q["id"] for q in g] for g in groups_of(questions)], random.Random(0), []
    for _ in range(times):
        ids = [i for g in rng.choices(groups, k=len(groups)) for i in g]
        values.append(sum(measure[i] for i in ids) / len(ids))
    values.sort()
    return [values[int(times * 0.025)], values[int(times * 0.975)]]


def compare(questions, before, after):
    """Compare two systems on the same questions."""
    a, b = {r["id"]: r for r in before}, {r["id"]: r for r in after}
    ids = [q["id"] for q in questions]
    correct = [i for i in ids if a[i]["exact"]]
    return {
        "questions": len(ids),
        "exact_before": sum(a[i]["exact"] for i in ids) / len(ids), "exact_after": sum(b[i]["exact"] for i in ids) / len(ids),
        "f1_before": sum(a[i]["f1"] for i in ids) / len(ids), "f1_after": sum(b[i]["f1"] for i in ids) / len(ids),
        "exact_change_range": spread(questions, {i: b[i]["exact"] - a[i]["exact"] for i in ids}),
        "f1_change_range": spread(questions, {i: b[i]["f1"] - a[i]["f1"] for i in ids}),
        "fixed": sum(not a[i]["exact"] and b[i]["exact"] for i in ids),
        "broken": sum(not b[i]["exact"] for i in correct), "correct_before": len(correct),
        "different_passages": sum(a[i]["found"] != b[i]["found"] for i in ids),
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--set", default="test", choices=["test", "full", "dev"])
    name = args.parse_args().set
    data = load(name)
    questions, passages = data["questions"], data["passages"]
    first, new = split(questions)
    print(f"{len(first)} repair questions, {len(new)} new questions")
    plain, facts = PlainSearch(passages), extract_all(passages)
    graphs = {"no repairs": GraphSearch(passages, facts, plain)}
    out = {"model": llm.MODEL, "facts": len(facts), "repair_ids": [q["id"] for q in first], "new_ids": [q["id"] for q in new],
           "logs": {}, "solved": {}, "answers": {}, "compare": {}}
    for label, checked in (("unchecked", False), ("checked", True)):
        repaired, out["logs"][label], out["solved"][label] = repair_graph(first, passages, facts, plain, checked)
        graphs[label] = GraphSearch(passages, repaired, plain)
    out["answers"]["plain"] = run(questions, passages, lambda q: plain.top(q["question"]))
    out["answers"]["oracle"] = run(questions, passages, lambda q: q["support"])
    for label, graph in graphs.items():
        out["answers"][label] = run(questions, passages, lambda q: graph.top(q["question"]))
    # the same system again: this shows how much the answers change by chance
    out["answers"]["no repairs, second run"] = run(questions, passages, lambda q: graphs["no repairs"].top(q["question"]), "second run")
    # does the graph help when both systems can look for missing facts?
    out["answers"]["plain with search again"] = solve_all(questions, plain, plain)
    out["answers"]["no repairs with search again"] = solve_all(questions, graphs["no repairs"], plain)
    out["answers"]["checked with search again"] = solve_all(questions, graphs["checked"], plain)
    out["hidden"] = hide_answers(new, passages, facts, plain, max(20, len(questions) // 5))
    base = out["answers"]["no repairs"]
    for part, qs in (("new", new), ("all", questions)):
        for label, rows in out["answers"].items():
            if label != "no repairs":
                out["compare"][f"{part}: {label}"] = compare(qs, base, rows)
    save(f"results/{name}-experiment-{llm.MODEL}.json", out)

    print(f"\n| Questions: system | Exact | F1 | Change in exact, 95% range | Fixed | Broken | Different passages |\n|---|---|---|---|---|---|---|")
    for label, c in out["compare"].items():
        low, high = c["exact_change_range"]
        print(f"| {label} | {c['exact_before']:.1%} to {c['exact_after']:.1%} | {c['f1_before']:.1%} to {c['f1_after']:.1%} "
              f"| {low:+.1%} to {high:+.1%} | {c['fixed']} | {c['broken']} of {c['correct_before']} | {c['different_passages']} |")
    for label, log in out["logs"].items():
        counts = defaultdict(int)
        for entry in log:
            counts[entry["status"]] += 1
        rows = out["solved"][label]
        print(f"{label}: {dict(counts)}; repair questions with help: exact {mean(rows, 'exact'):.1%}, F1 {mean(rows, 'f1'):.1%}, {mean(rows, 'tokens'):.0f} tokens")
    reasons = defaultdict(int)
    for row in out["solved"]["checked"]:
        for step in row["trace"]:
            reasons[step["reason"]] += 1
    print(f"reasons for failures: {dict(reasons)}")
    unknown = sum(r["answer"] == repair.UNKNOWN for r in out["hidden"])
    print(f"answer passage removed: said I don't know for {unknown} of {len(out['hidden'])}, still exact for {sum(r['exact'] for r in out['hidden']):.0f}")
