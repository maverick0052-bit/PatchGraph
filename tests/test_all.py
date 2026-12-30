import io

import pytest

import experiment
import run
import tune
import undo
from patchgraph import cache, data, graph, llm, repair, score, search


@pytest.fixture(autouse=True)
def empty_cache(monkeypatch):
    monkeypatch.setattr(cache, "PATH", ":memory:")
    monkeypatch.setattr(cache, "_db", None)
    # the tests must not depend on the chosen settings
    for setting, value in {"same": 0.9, "follow": 0.5, "fact_count": 5, "passage_weight": 0.3}.items():
        monkeypatch.setattr(graph.GraphSearch, setting, value)


def question(id, facts):
    return {"id": id, "question_decomposition": [{"id": f} for f in facts], "facts": facts}


def test_groups_stay_whole_and_sets_share_no_fact():
    qs = [question("a", [1, 2]), question("b", [2, 3]), question("c", [4, 3]), question("d", [9, 8]), question("e", [7, 6])]
    assert sorted(len(g) for g in data.group_by_shared_fact(qs)) == [1, 1, 3]
    test, dev = data.sample(qs, 3, 2)
    assert test and dev
    assert not {f for q in test for f in data.facts(q)} & {f for q in dev for f in data.facts(q)}


def test_related_keeps_only_whole_groups_of_two_or_more():
    qs = [question("a", [1]), question("b", [1]), question("c", [5]), question("d", [6]), question("e", [6]), question("f", [6])]
    assert [q["id"] for q in data.related(qs, 4)] == ["a", "b"]


def test_split_puts_related_questions_in_both_halves():
    first, new = experiment.split([question("a", [1]), question("b", [1]), question("c", [5])])
    assert len(first) == 2 and len(new) == 1
    assert new[0]["id"] in "ab"


def test_scores():
    assert score.exact("The Beatles.", ["Beatles"]) == 1
    assert score.exact("USA", ["United States", "USA"]) == 1
    assert score.f1("June 1982", ["June 4 1982"]) == 0.8
    assert score.f1("", ["Paris"]) == 0
    assert score.recall([1, 5], [1, 2]) == 0.5


def test_keyword_search_finds_rare_word():
    passages = ["the cat sat on the mat", "the dog ran", "the zebra ran on the mat"]
    assert search.BM25(passages).top("the zebra", 1) == [2]
    assert search.BM25(passages).top("unknown", 3) == []


def test_fusion_prefers_passage_in_both_lists():
    assert search.fuse([[1, 2], [3, 2]], 1) == [2]


def test_saved_reply_is_used_and_repeat_asks_again(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "post", lambda *a, **k: (calls.append(1), {
        "choices": [{"message": {"content": '{"x": "1"}'}}], "usage": {"total_tokens": 7}})[1])
    assert llm.chat("p", {"x": llm.TEXT}) == llm.chat("p", {"x": llm.TEXT}) == ({"x": "1"}, 7)
    assert len(calls) == 1
    llm.chat("p", {"x": llm.TEXT}, repeat="2")
    assert len(calls) == 2


def test_network_drop_is_tried_again(monkeypatch):
    replies = [llm.urllib.error.URLError("no network"), io.BytesIO(b'{"ok": 1}')]

    def urlopen(*a, **k):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm.post("http://x", {}) == {"ok": 1}


def test_extract_drops_facts_with_wrong_passage_and_splits_cut_off_reply(monkeypatch):
    def reply(prompt, properties, max_tokens):
        if "[0]" in prompt and "[1]" in prompt:
            return {}, 5
        n = 0 if "[0]" in prompt else 1
        row = {"subject": "Ann", "relation": "is", "object": "teacher"}
        return {"facts": [{**row, "passage": n}, {**row, "passage": 99}]}, 5
    monkeypatch.setattr(llm, "chat", reply)
    assert graph.extract([(0, "a"), (1, "b")]) == ([["Ann", "is", "teacher", 0], ["Ann", "is", "teacher", 1]], 15)


# A small world for the graph and the repairs.
PASSAGES = ["Ann Lee teaches Bo Roy.", "Bo Roy sings.", "Ann Lee was born in Oslo.", "Cats sleep."]
FACTS = [["Ann Lee", "teaches", "Bo Roy", 0], ["Bo Roy", "is", "singer", 1], ["Cats", "do", "sleep", 3]]
BORN = ["Ann Lee", "born in", "Oslo", 2]
Q = {"id": "q", "question": "Where was the teacher of Bo Roy born", "answers": ["Oslo"], "hops": 2, "support": [0, 2], "facts": [1]}


@pytest.fixture
def world(monkeypatch):
    """Vectors have one place for each word. The AI answers only when it sees the passage about Oslo."""
    vocabulary = sorted({w for p in PASSAGES for w in search.words(p)} | {"where", "teacher"})
    monkeypatch.setattr(llm, "embed", lambda texts: [[1e-3 + (w in search.words(t)) for w in vocabulary] for t in texts])
    monkeypatch.setattr(llm, "rerank", lambda q, texts: [len(set(search.words(q)) & set(search.words(t))) for t in texts])
    look = {"place": "passage", "number": 1, "quote": "Ann Lee was born in Oslo", "subject": "Ann Lee", "relation": "born in", "object": "Oslo"}

    def chat(prompt, properties, max_tokens=0, repeat=""):
        if "found" in properties:
            found = PASSAGES[2] in prompt
            return {"reasoning": "", "found": found, "answer": "Oslo" if found else "", "missing_subject": "Ann Lee",
                    "missing_relation": "was born in"}, 1
        return (look if "place" in properties else {"proved": True}), 1
    monkeypatch.setattr(llm, "chat", chat)
    return look


def test_graph_reaches_passage_that_the_question_does_not_mention(world):
    found = graph.GraphSearch(PASSAGES, FACTS + [BORN], search.PlainSearch(PASSAGES)).top("who teaches Bo Roy", 3)
    assert sorted(found) == [0, 1, 2]


def small_graph(monkeypatch, facts=FACTS):
    top = graph.GraphSearch.top
    monkeypatch.setattr(graph.GraphSearch, "top", lambda self, q, k=2: top(self, q, k))
    return graph.GraphSearch(PASSAGES, facts, search.PlainSearch(PASSAGES))


def test_missing_link_is_repaired_with_proof(world, monkeypatch):
    result = repair.solve(Q["question"], small_graph(monkeypatch), search.PlainSearch(PASSAGES))
    assert result["answer"] == "Oslo"
    assert result["trace"][0]["reason"] == "not in graph"
    assert result["repairs"] == [{"fact": BORN, "quote": world["quote"]}]
    assert repair.proved(result["repairs"][0], PASSAGES)


def test_invented_quote_is_rejected(world):
    assert not repair.proved({"fact": BORN, "quote": "Ann Lee was born in Rome"}, PASSAGES)
    assert not repair.proved({"fact": BORN, "quote": ""}, PASSAGES)


def test_no_document_gives_i_dont_know_and_no_repair(world, monkeypatch):
    world.update(place="none", number=0)
    result = repair.solve(Q["question"], small_graph(monkeypatch), search.PlainSearch(PASSAGES))
    assert result["answer"] == repair.UNKNOWN and not result["repairs"]
    assert result["trace"] == [{"subject": "Ann Lee", "relation": "was born in", "reason": "not in documents"}]


def test_repair_that_breaks_an_earlier_answer_is_rejected(world, monkeypatch):
    small_graph(monkeypatch)
    plain = search.PlainSearch(PASSAGES)
    facts, log, _ = experiment.repair_graph([Q], PASSAGES, FACTS, plain, checked=True)
    assert BORN in facts and log[0]["status"] == "saved"
    monkeypatch.setattr(repair, "broken", lambda earlier, graph: ["old"])
    facts, log, _ = experiment.repair_graph([Q], PASSAGES, FACTS, plain, checked=True)
    assert BORN not in facts and log[0]["status"] == "rejected: breaks an earlier answer"


def test_broken_finds_changed_wrong_answer(world, monkeypatch):
    now = small_graph(monkeypatch)
    before = [0, 2]
    assert now.top(Q["question"]) != before
    assert repair.broken({"q": (Q, before)}, now) == ["q"]
    assert repair.broken({"q": (Q, now.top(Q["question"]))}, now) == []


def test_hidden_passage_is_never_used(world):
    g = graph.GraphSearch(PASSAGES, FACTS + [BORN], search.PlainSearch(PASSAGES), hide=[2])
    assert 2 not in g.top(Q["question"], 3) and BORN not in g.facts
    assert 2 not in search.PlainSearch(PASSAGES).top("Ann Lee born Oslo", 3, hide=[2])


def test_search_again_works_without_a_graph(world, monkeypatch):
    plain = search.PlainSearch(PASSAGES)
    monkeypatch.setattr(plain, "top", lambda q, k=5, hide=(): [0, 1] if q == Q["question"] else [2])
    assert repair.solve(Q["question"], plain, plain)["answer"] == "Oslo"


def test_choice_prefers_the_middle_of_the_grid_when_recall_is_almost_equal():
    lucky, middle, worse = (0.704, 0.4, 0.85, 0.3, 5, 0.1), (0.7, 0.4, 0.9, 0.5, 10, 1), (0.69, 0.4, 0.9, 0.5, 10, 0.3)
    assert tune.choose([lucky, middle, worse]) == middle
    assert tune.choose([(0.71, *lucky[1:]), middle, worse])[0] == 0.71


def test_undo():
    result = {"logs": {"checked": [{"number": 1, "status": "saved", "fact": BORN}]}}
    assert undo.active(result) == [BORN]
    undo.undo(result, 1)
    assert undo.active(result) == []
    with pytest.raises(SystemExit):
        undo.undo(result, 1)


def test_compare_counts_fixed_and_broken():
    qs = [question("a", [1]), question("b", [2])]
    row = lambda id, exact: {"id": id, "exact": exact, "f1": exact, "found": []}
    c = experiment.compare(qs, [row("a", 1), row("b", 0)], [row("a", 0), row("b", 1)])
    assert (c["fixed"], c["broken"], c["correct_before"]) == (1, 1, 1)
