"""Choose the graph search settings on the practice questions and save them in data/settings.json.

It needs no AI requests after the facts are extracted.
"""
import json
from itertools import product

from patchgraph import score
from patchgraph.graph import GraphSearch, extract_all
from patchgraph.search import PlainSearch
from run import load

GRID = {"same": (0.85, 0.9, 1.1),  # 1.1 links no names
        "follow": (0.3, 0.5, 0.7), "fact_count": (5, 10, 20), "passage_weight": (0.1, 0.3, 1)}


def choose(rows):
    """From the rows within 0.005 of the best recall, take the one nearest to the middle of the grid.

    One lucky row means little on a small set. A row is (recall, all found, one value for each setting).
    """
    best = max(row[0] for row in rows)
    near = [row for row in rows if row[0] >= best - 0.005]
    return min(near, key=lambda row: (sum(abs(v.index(x) - len(v) // 2) for v, x in zip(GRID.values(), row[2:])), -row[0], -row[1]))


if __name__ == "__main__":
    data = load("dev")
    passages, questions = data["passages"], data["questions"]
    plain, facts = PlainSearch(passages), extract_all(passages)

    def measure(search):
        """(mean recall, part of the questions with all needed passages)"""
        values = [score.recall(search.top(q["question"]), q["support"]) for q in questions]
        return sum(values) / len(values), sum(v == 1 for v in values) / len(values)

    print("plain: recall %.3f, all found %.3f" % measure(plain))
    rows = []
    for GraphSearch.same in GRID["same"]:
        graph = GraphSearch(passages, facts, plain)
        for graph.follow, graph.fact_count, graph.passage_weight in product(GRID["follow"], GRID["fact_count"], GRID["passage_weight"]):
            rows.append((*measure(graph), graph.same, graph.follow, graph.fact_count, graph.passage_weight))
    print("recall | all found | same | follow | fact_count | passage_weight")
    for row in sorted(rows, reverse=True)[:15]:
        print("%.3f | %.3f | %s | %s | %s | %s" % row)
    chosen = choose(rows)
    print("chosen: %.3f | %.3f | %s | %s | %s | %s" % chosen)
    with open("data/settings.json", "w", encoding="utf-8") as f:
        json.dump(dict(zip(GRID, chosen[2:])), f, indent=1)
