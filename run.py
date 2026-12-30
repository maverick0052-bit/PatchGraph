"""Answer the questions with one system and report the scores.

python run.py plain            strong plain RAG on the test questions
python run.py graph            GraphRAG with no repairs
python run.py oracle           give the AI the correct passages (the best score this AI can reach)
python run.py plain --set dev  use the practice questions
"""
import argparse
import json

from patchgraph import llm, repair, score
from patchgraph.graph import GraphSearch, extract_all
from patchgraph.search import PlainSearch


def load(name):
    return json.load(open(f"data/{name}.json", encoding="utf-8"))


def save(path, value):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1, ensure_ascii=False)


def grade(q, answer, found, **more):
    return {"id": q["id"], "question": q["question"], "hops": q["hops"], "answer": answer, "gold": q["answers"],
            "found": found, "exact": score.exact(answer, q["answers"]), "f1": score.f1(answer, q["answers"]),
            "recall": score.recall(found, q["support"]), **more}


def run(questions, passages, search, repeat=""):
    rows = []
    for n, q in enumerate(questions, 1):
        found = search(q)
        reply = repair.ask(q["question"], [passages[i] for i in found], repeat)
        rows.append(grade(q, reply["answer"], found, tokens=reply["tokens"], reasoning=reply["reasoning"]))
        print(f"answers: {n}/{len(questions)}", end="\r", flush=True)
    return rows


def report(rows):
    def mean(part, key):
        return sum(map(key, part)) / len(part)
    print("\n| Questions | Count | Exact | F1 | Recall@5 | All facts found | I don't know | Tokens |")
    print("|---|---|---|---|---|---|---|---|")
    for name, part in [("All", rows)] + [(f"{h} facts", [r for r in rows if r["hops"] == h]) for h in (2, 3, 4)]:
        if part:
            print(f"| {name} | {len(part)} | {mean(part, lambda r: r['exact']):.1%} | {mean(part, lambda r: r['f1']):.1%} "
                  f"| {mean(part, lambda r: r['recall']):.1%} | {mean(part, lambda r: r['recall'] == 1):.1%} "
                  f"| {mean(part, lambda r: r['answer'] == repair.UNKNOWN):.1%} | {mean(part, lambda r: r['tokens']):.0f} |")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("system", choices=["plain", "graph", "oracle"])
    args.add_argument("--set", default="test", choices=["test", "full", "dev"])
    args = args.parse_args()
    data = load(args.set)
    if args.system == "plain":
        plain = PlainSearch(data["passages"])
        search = lambda q: plain.top(q["question"])
    elif args.system == "graph":
        graph = GraphSearch(data["passages"], extract_all(data["passages"]), PlainSearch(data["passages"]))
        search = lambda q: graph.top(q["question"])
    else:
        search = lambda q: q["support"]
    rows = run(data["questions"], data["passages"], search)
    save(f"results/{args.set}-{args.system}-{llm.MODEL}.json", rows)
    report(rows)
