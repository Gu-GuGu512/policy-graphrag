import json
from pathlib import Path

import pytest

from pgrag import config
from pgrag.bm25 import BM25
from pgrag.graph import GraphError, build_graph
from pgrag.retrieve import bm25_context, graph_context
from pgrag.score import hit_point, load_synonyms, score_answer
from pgrag.text import build_chunks, normalize, parse_docs

EXPECTED_DOCS = 16


@pytest.fixture(scope="module")
def docs():
    return parse_docs(config.DOCS_DIR)


@pytest.fixture(scope="module")
def relations():
    return json.loads(config.RELATIONS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def questions():
    return json.loads(config.QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]


@pytest.fixture(scope="module")
def graph(docs, relations):
    return build_graph(relations, docs)


@pytest.fixture(scope="module")
def chunks(docs):
    return build_chunks(docs, config.MAX_CHUNK_CHARS)


@pytest.fixture(scope="module")
def synonyms():
    return load_synonyms(config.SYNONYMS_PATH)


def test_docs_are_parsed(docs):
    assert len(docs) == EXPECTED_DOCS
    for doc in docs:
        assert doc.title
        assert len(doc.sections) >= 4
        assert all(section.text for section in doc.sections)


def test_chunks_are_deterministic_and_bounded(docs):
    first = build_chunks(docs, config.MAX_CHUNK_CHARS)
    second = build_chunks(docs, config.MAX_CHUNK_CHARS)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert all(len(c.text) <= config.MAX_CHUNK_CHARS for c in first)


def test_gold_evidence_quotes_exist(docs, questions):
    section_text = {
        (doc.doc_id, section.title): section.text
        for doc in docs
        for section in doc.sections
    }
    for question in questions:
        for evidence in question["gold_evidence"]:
            key = (evidence["doc"], evidence["section"])
            assert key in section_text, f"{question['id']} references unknown section {key}"
            assert normalize(evidence["quote"]) in normalize(section_text[key]), (
                f"{question['id']} quote not found in {key}: {evidence['quote']}"
            )


def test_question_schema(questions):
    assert len(questions) == 30
    ids = [q["id"] for q in questions]
    assert len(set(ids)) == 30
    assert {q["type"] for q in questions} == {"single", "multi", "aggregate", "refusal"}
    for question in questions:
        assert question["gold_points"]
        if question["type"] == "refusal":
            assert question["gold_evidence"] == []
        else:
            assert question["gold_evidence"]


def test_synonyms_cover_every_gold_point(questions, synonyms):
    for question in questions:
        for point in question["gold_points"]:
            assert point in synonyms, f"missing synonyms for {point}"


def test_graph_builds_and_validates(graph):
    assert len(graph.nodes) > 50
    assert len(graph.edges) > 100
    assert all(edge.doc for edge in graph.edges)


def test_graph_rejects_bad_quote(docs, relations):
    broken = json.loads(json.dumps(relations))
    broken["edges"][0]["evidence"]["quote"] = "这句话不在原文里"
    with pytest.raises(GraphError):
        build_graph(broken, docs)


def test_refusal_questions_link_nothing(graph, questions):
    for question in questions:
        if question["type"] == "refusal":
            assert graph.link(question["question"]) == []


def test_answerable_questions_link_something(graph, questions):
    for question in questions:
        if question["type"] != "refusal":
            assert graph.link(question["question"]), question["id"]


def test_bm25_finds_relevant_section(chunks):
    bm25 = BM25([c.text for c in chunks])
    hits = bm25.search("公示期不少于几个工作日", config.TOP_K)
    sections = [chunks[i] for i, _ in hits]
    assert any(c.doc == "D06" and c.section == "3. 公示期限" for c in sections)


def test_graph_context_is_empty_for_refusals(graph, questions):
    for question in questions:
        if question["type"] == "refusal":
            ctx = graph_context(graph, question["question"], config.HOPS)
            assert ctx.chars == 0


def test_bm25_context_shape(chunks):
    bm25 = BM25([c.text for c in chunks])
    ctx = bm25_context("公派访学提前多少天", chunks, bm25, config.TOP_K)
    assert ctx.chars > 0
    assert len(ctx.citations) == config.TOP_K


def test_scoring_logic(synonyms):
    question = {
        "id": "QT",
        "type": "single",
        "gold_points": ["提前60日"],
        "gold_evidence": [{"doc": "D01", "section": "4. 申请与审批流程", "quote": "x"}],
    }
    answer = {
        "qid": "QT",
        "answer": "应至少提前 60 天提交。",
        "citations": ["D01#4. 申请与审批流程"],
        "refused": False,
    }
    row = score_answer(question, answer, synonyms)
    assert row["hit_rate"] == 1.0
    assert row["citation_precision"] == 1.0
    assert row["citation_recall"] == 1.0
    assert hit_point("文档中未涉及该事项。", "文档中未涉及", synonyms)


def _load_answers(scheme):
    path = config.ANSWERS_DIR / f"answers.{scheme}.json"
    assert path.exists(), f"missing {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_answers_schema(questions):
    for scheme in config.SCHEMES:
        data = _load_answers(scheme)
        answers = data["answers"]
        assert data["scheme"] == scheme
        assert [a["qid"] for a in answers] == [q["id"] for q in questions]
        for answer in answers:
            assert answer["answer"].strip()
            assert isinstance(answer["citations"], list)
            assert isinstance(answer["refused"], bool)


def test_answers_cite_only_retrieved_sections():
    for scheme in config.SCHEMES:
        contexts = json.loads(
            (config.CONTEXTS_DIR / f"{scheme}.json").read_text(encoding="utf-8")
        )["items"]
        allowed = {c["qid"]: {normalize(x) for x in c["citations"]} for c in contexts}
        for answer in _load_answers(scheme)["answers"]:
            for citation in answer["citations"]:
                assert normalize(citation) in allowed[answer["qid"]], (
                    f"{scheme} {answer['qid']} cites {citation!r} not present in retrieved context"
                )
