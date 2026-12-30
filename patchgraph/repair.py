"""Answer a question, find the reason for a failure, and propose a repair with proof."""
import re

from . import llm, score

UNKNOWN = "I don't know"

ASK = """Answer the question from the passages. The answer can need facts from more than one passage.
Write the reasoning in one or two short sentences.
If the passages hold all the facts that you need, set "found" to true and write only the short answer, such as a name, a date or a number, without extra words or details.
If a fact is missing, do not guess. Set "found" to false, set "answer" to "I don't know", and describe the first missing fact:
"missing_subject" is the known name that the fact is about, and "missing_relation" is what you must know about it.

{passages}

Question: {question}"""
ASK_FIELDS = {"reasoning": llm.TEXT, "found": {"type": "boolean"}, "answer": llm.TEXT,
              "missing_subject": llm.TEXT, "missing_relation": llm.TEXT}

LOOK = """We look for one missing fact.
Subject: {subject}
We must know: {relation}
It is needed for this question: {question}

Known facts:
{facts}

Passages:
{passages}

If a known fact gives the missing fact, set "place" to "fact" and "number" to the number of the fact.
If not, and a passage gives the missing fact, set "place" to "passage" and "number" to the number of the passage. Copy into "quote" the exact words that prove it.
If neither gives it, set "place" to "none" and "number" to 0.
For "fact" and "passage", write the missing fact as subject, relation, object. Use full names, and say only what the source says."""
LOOK_FIELDS = {"place": {"type": "string", "enum": ["fact", "passage", "none"]}, "number": {"type": "integer"},
               "quote": llm.TEXT, "subject": llm.TEXT, "relation": llm.TEXT, "object": llm.TEXT}

CHECK = """Passage:
{passage}

Quote from the passage: "{quote}"
Claim: {subject} | {relation} | {object}

Does the passage, with this quote, prove the claim? Other words with the same meaning are fine, and so is a fact that follows directly from the text.
Set "proved" to false if the claim adds something that the passage does not support, or if the quote is about something else."""


def ask(question, passages, repeat=""):
    reply, tokens = llm.chat(ASK.format(passages="\n\n".join(passages), question=question), ASK_FIELDS, repeat=repeat)
    reply = {f: reply.get(f, "") for f in ASK_FIELDS} | {"tokens": tokens}
    return reply if reply["found"] else reply | {"answer": UNKNOWN}


def squash(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_exists(quote, passage):
    return len(squash(quote)) >= 10 and squash(quote) in squash(passage)


def solve(question, graph, plain, steps=3):
    """Answer the question. After each failure, look for the missing fact and try again.

    The result holds the answer, the reason for each failure, and the repairs that the graph needs.
    """
    found, trace, repairs = graph.top(question), [], []
    reply = ask(question, [graph.passages[i] for i in found])
    tokens = reply["tokens"]
    while not reply["found"] and len(trace) < steps:
        subject, relation = reply["missing_subject"], reply["missing_relation"]
        near = [i for i, _ in graph.close_facts(f"{subject} {relation}", 10)]
        pages = plain.top(f"{subject} {relation}", hide=graph.hide)
        look, used = llm.chat(LOOK.format(
            subject=subject, relation=relation, question=question,
            facts="\n".join(f"[{n}] " + " | ".join(graph.facts[i][:3]) for n, i in enumerate(near, 1)),
            passages="\n\n".join(f"[{n}] {graph.passages[i]}" for n, i in enumerate(pages, 1)),
        ), LOOK_FIELDS)
        tokens += used
        place, n = look.get("place"), look.get("number", 0)
        step = {"subject": subject, "relation": relation, "reason": "not in documents"}
        trace.append(step)
        if place == "fact" and 1 <= n <= len(near):
            fact = graph.facts[near[n - 1]]
            step.update(reason="search missed it", fact=fact)
            page = fact[3]
        elif place == "passage" and 1 <= n <= len(pages) and score.normalize(look["subject"]) and score.normalize(look["object"]):
            page = pages[n - 1]
            step.update(reason="not in graph", fact=[look["subject"], look["relation"], look["object"], page], quote=look["quote"])
            repairs.append({"fact": step["fact"], "quote": look["quote"]})
        else:
            break
        if page in found and any(t is not step and t.get("fact") == step["fact"] for t in trace):
            break  # the same fact again gives no new information
        found = [page] + [i for i in found if i != page]
        reply = ask(question, [graph.passages[i] for i in found])
        tokens += reply["tokens"]
    return {"answer": reply["answer"], "found": found, "trace": trace, "repairs": repairs, "tokens": tokens}


def proved(repair, passages):
    """Check 1: the quote is really in the passage, and it proves the fact."""
    s, r, o, page = repair["fact"]
    if not quote_exists(repair["quote"], passages[page]):
        return False
    reply, _ = llm.chat(CHECK.format(passage=passages[page], quote=repair["quote"], subject=s, relation=r, object=o),
                        {"reasoning": llm.TEXT, "proved": {"type": "boolean"}})
    return reply.get("proved", False)


def broken(earlier, graph):
    """Check 2: return the earlier questions that were correct and are now wrong.

    `earlier` maps a question id to (question, the passages that it used). A question is asked again only
    if the change gives it different passages.
    """
    wrong = []
    for id, (q, before) in earlier.items():
        now = graph.top(q["question"])
        if now != before and not score.exact(ask(q["question"], [graph.passages[i] for i in now])["answer"], q["answers"]):
            wrong.append(id)
    return wrong
