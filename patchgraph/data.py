"""Make a small, fixed sample of MuSiQue questions and the passages they need."""
import json
import random
import sys
from collections import defaultdict


def facts(question):
    return {step["id"] for step in question["question_decomposition"]}


def group_by_shared_fact(questions):
    """Put questions in the same group when a chain of shared facts connects them."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for q in questions:
        first, *rest = sorted(facts(q))
        root(first)
        for fact in rest:
            parent[root(fact)] = root(first)
    groups = defaultdict(list)
    for q in questions:
        groups[root(min(facts(q)))].append(q)
    return list(groups.values())


def sample(questions, test_size, dev_size, seed=0):
    """Whole groups go to test first, then to dev, so the two sets share no fact."""
    groups = group_by_shared_fact(questions)
    random.Random(seed).shuffle(groups)
    test, dev = [], []
    for group in groups:
        if len(test) + len(group) <= test_size:
            test += group
        elif len(dev) + len(group) <= dev_size:
            dev += group
    return test, dev


def related(questions, size):
    """Keep only whole groups with two or more questions. Only these can show that a repair helps another question."""
    kept = []
    for group in group_by_shared_fact(questions):
        if len(group) > 1 and len(kept) + len(group) <= size:
            kept += group
    return kept


def key(paragraphs, idx):
    return next((p["title"], p["paragraph_text"]) for p in paragraphs if p["idx"] == idx)


def build(questions):
    """Return (passages, questions); each question lists its supporting passage numbers."""
    index, rows = {}, []
    for q in questions:
        support = []
        for p in q["paragraphs"]:
            i = index.setdefault((p["title"], p["paragraph_text"]), len(index))
            if p["is_supporting"]:
                support.append(i)
        rows.append({
            "id": q["id"], "question": q["question"],
            "answers": [q["answer"], *q["answer_aliases"]],
            "hops": len(q["question_decomposition"]),
            "facts": sorted(facts(q)), "support": sorted(set(support)),
            # the passage with the last fact, which holds the answer
            "last": index[key(q["paragraphs"], q["question_decomposition"][-1]["paragraph_support_idx"])],
        })
    return [f"{title}\n{text}" for title, text in index], rows


if __name__ == "__main__":
    questions = json.load(open(sys.argv[1], encoding="utf-8"))
    test, dev = sample(questions, 200, 50)
    small = related(test, 100)
    # "full" starts with the small test, so the facts that were extracted for it are used again
    for name, part in (("test", small), ("full", small + [q for q in test if q not in small]), ("dev", dev)):
        passages, rows = build(part)
        with open(f"data/{name}.json", "w", encoding="utf-8") as f:
            json.dump({"passages": passages, "questions": rows}, f, indent=1, ensure_ascii=False)
        print(f"{name}: {len(rows)} questions, {len(passages)} passages")
