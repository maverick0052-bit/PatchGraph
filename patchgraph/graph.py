"""Build a graph of facts from the passages, and search it.

The search follows the idea of HippoRAG 2 (https://arxiv.org/abs/2502.14802): start at the facts that look like the
question and at the passages from plain search, then let the score flow along the links to passages that the question
does not mention.
"""
import json
import os
from collections import defaultdict

import numpy as np

from . import llm
from .score import normalize
from .search import QUERY_PREFIX, embed_all

BATCH = 5  # passages in one request; with 10, the AI left out many facts
PROMPT = """Extract every fact from each numbered passage as subject, relation, object. Most passages hold 5 to 15 facts.
- Use only what the passage says.
- Use full names. Replace words such as "he", "it" or "the band" with the name.
- Say what each thing is, such as "Casa Loma | is | castle" or "Casa Loma | located in | Toronto".
- Keep names, dates, places, roles, works and family links. One fact holds one link.
- "passage" is the number of the passage that states the fact.

{passages}"""
FACTS = {"facts": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["passage", "subject", "relation", "object"],
    "properties": {"passage": {"type": "integer"}, "subject": llm.TEXT, "relation": llm.TEXT, "object": llm.TEXT},
}}}


def extract(numbered):
    """Return ([subject, relation, object, passage number] rows, tokens used) for a list of (number, passage)."""
    reply, tokens = llm.chat(PROMPT.format(passages="\n\n".join(f"[{i}] {p}" for i, p in numbered)), FACTS, 32000)
    if not reply:  # the reply was cut off, so use smaller batches
        if len(numbered) == 1:
            return [], tokens
        half = len(numbered) // 2
        (a, x), (b, y) = extract(numbered[:half]), extract(numbered[half:])
        return a + b, tokens + x + y
    allowed = {i for i, _ in numbered}
    return [[r["subject"], r["relation"], r["object"], r["passage"]] for r in reply["facts"]
            if r["passage"] in allowed and normalize(r["subject"]) and normalize(r["object"])], tokens


def extract_all(passages):
    facts, tokens = [], 0
    for start in range(0, len(passages), BATCH):
        rows, used = extract(list(enumerate(passages))[start:start + BATCH])
        facts, tokens = facts + rows, tokens + used
        print(f"facts: passage {min(start + BATCH, len(passages))}/{len(passages)}", end="\r", flush=True)
    print(f"\n{len(facts)} facts, {tokens} tokens")
    return facts


def name(entity):
    return " ".join(normalize(entity))


class GraphSearch:
    # defaults; tune.py chooses the values on the practice questions and saves them in data/settings.json
    same = 0.9  # names with this similarity or more are linked
    follow = 0.5  # part of the score that flows on in each step
    fact_count = 5  # facts to start from
    passage_weight = 0.3  # start score of the best passage from plain search

    def __init__(self, passages, facts, plain, hide=()):
        """Passages in `hide` are treated as missing."""
        self.passages, self.plain, self.hide = passages, plain, list(hide)
        self.facts = facts = [f for f in facts if f[3] not in hide]
        self.fact_vectors = embed_all([" ".join(f[:3]) for f in facts])
        names = sorted({name(e) for f in facts for e in (f[0], f[2])})
        name_vectors = embed_all(names)
        # nodes: first all passages, then all names
        self.node = {n: len(passages) + i for i, n in enumerate(names)}
        links = defaultdict(float)
        for s, _, o, p in facts:
            s, o = self.node[name(s)], self.node[name(o)]
            links[s, o] += 1
            links[p, s] = links[p, o] = 1
        for i in range(0, len(names), 1000):
            for a, b in zip(*np.nonzero(name_vectors[i:i + 1000] @ name_vectors.T >= self.same)):
                if a + i < b:
                    links[len(passages) + int(a) + i, len(passages) + int(b)] += 1
        pairs = np.array([(a, b) for a, b in links if a != b])
        weights = np.array([w for (a, b), w in links.items() if a != b])
        self.a, self.b = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
        self.size = len(passages) + len(names)
        out = np.bincount(self.a, np.r_[weights, weights], self.size)
        self.share = np.r_[weights, weights] / out[self.a]

    def flow(self, start):
        """Personalized PageRank: the score flows along the links and always returns to the start nodes."""
        start = start / start.sum()
        score = start
        for _ in range(30):
            score = (1 - self.follow) * start + self.follow * np.bincount(self.b, score[self.a] * self.share, self.size)
        return score

    def close_facts(self, text, k):
        scores = self.fact_vectors @ embed_all([QUERY_PREFIX + text])[0]
        return [(int(i), float(scores[i])) for i in np.argsort(-scores)[:k]]

    def top(self, question, k=5):
        start = np.zeros(self.size)
        for rank, i in enumerate(self.plain.top(question, 20, hide=self.hide), 1):
            start[i] = self.passage_weight / rank
        for i, score in self.close_facts(question, self.fact_count):
            for entity in (self.facts[i][0], self.facts[i][2]):
                start[self.node[name(entity)]] += max(score, 0) / 2
        rank = self.flow(start)[:len(self.passages)]
        rank[self.hide] = -1
        return [int(i) for i in np.argsort(-rank)[:k]]


if os.path.exists("data/settings.json"):
    for setting, value in json.load(open("data/settings.json", encoding="utf-8")).items():
        setattr(GraphSearch, setting, value)
