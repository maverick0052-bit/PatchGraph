"""Standard question-answering scores (SQuAD style). Each score is from 0 to 1."""
import re
import string
from collections import Counter


def normalize(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def exact(answer, gold):
    return float(any(normalize(answer) == normalize(g) for g in gold))


def f1(answer, gold):
    """Word overlap with the best matching correct answer."""
    def one(a, g):
        a, g = normalize(a), normalize(g)
        same = sum((Counter(a) & Counter(g)).values())
        return 2 * same / (len(a) + len(g)) if same else 0.0
    return max(one(answer, g) for g in gold)


def recall(found, support):
    return len(set(found) & set(support)) / len(support)
