"""Strong plain RAG search: vector search + keyword search, then reranking."""
import math
import re
from collections import Counter, defaultdict

import numpy as np

from . import cache, llm

# The embedding model was trained with this text before each question.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# shortcut: the embedding model reads 512 tokens, so vectors ignore the end of longer passages; split them if recall suffers
EMBED_CHARS = 1500


def words(text):
    return re.findall(r"\w+", text.lower())


class BM25:
    """Keyword search. A rare word that matches counts more than a common one."""

    def __init__(self, passages, k1=1.5, b=0.75):
        docs = [Counter(words(p)) for p in passages]
        mean = sum(d.total() for d in docs) / len(docs)
        found_in = Counter(w for d in docs for w in d)
        self.size, self.weights = len(docs), defaultdict(list)
        for i, d in enumerate(docs):
            for w, n in d.items():
                idf = math.log(1 + (len(docs) - found_in[w] + 0.5) / (found_in[w] + 0.5))
                self.weights[w].append((i, idf * n * (k1 + 1) / (n + k1 * (1 - b + b * d.total() / mean))))

    def top(self, query, k):
        scores = np.zeros(self.size)
        for w in words(query):
            for i, s in self.weights.get(w, ()):
                scores[i] += s
        return [int(i) for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]


def fuse(rankings, k):
    """Reciprocal rank fusion: a passage that is high in several lists goes to the top."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            scores[i] += 1 / (60 + rank)
    return sorted(scores, key=lambda i: -scores[i])[:k]


def unit(vectors):
    v = np.asarray(vectors, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed_all(texts):
    """Make one vector for each text. Only new texts go to the model."""
    texts = [t[:EMBED_CHARS] for t in texts]
    keys = [cache.key("vector", t) for t in texts]
    vectors = {k: cache.get(k) for k in keys}
    new = list({k: t for k, t in zip(keys, texts) if vectors[k] is None}.items())
    for i in range(0, len(new), 64):
        rows = [(k, v.tobytes()) for (k, _), v in zip(new[i:i + 64], unit(llm.embed([t for _, t in new[i:i + 64]])))]
        cache.put(rows)
        vectors.update(rows)
        print(f"vectors: {min(i + 64, len(new))}/{len(new)}", end="\r", flush=True)
    return np.array([np.frombuffer(vectors[k], dtype=np.float32) for k in keys])


class PlainSearch:
    hide = ()

    def __init__(self, passages):
        self.passages, self.keyword, self.saved = passages, BM25(passages), {}
        self.vectors = embed_all(passages)

    def close_facts(self, text, k):
        return []  # plain search has no graph

    def top(self, question, k=5, pool=20, hide=()):
        """Return the numbers of the best k passages (k <= pool). Passages in `hide` are treated as missing."""
        if (question, *hide) in self.saved:
            return self.saved[question, *hide][:k]
        query = embed_all([QUERY_PREFIX + question])[0]
        by_meaning = [int(i) for i in np.argsort(-(self.vectors @ query))]
        rankings = [[i for i in r if i not in hide][:pool] for r in (by_meaning, self.keyword.top(question, pool + len(hide)))]
        candidates = fuse(rankings, pool)
        scores = llm.rerank(question, [self.passages[i] for i in candidates])
        self.saved[question, *hide] = [i for _, i in sorted(zip(scores, candidates), key=lambda x: -x[0])]
        return self.saved[question, *hide][:k]
