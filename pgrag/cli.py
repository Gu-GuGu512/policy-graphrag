import argparse
import json

from . import config
from .bm25 import BM25
from .graph import build_graph
from .retrieve import bm25_context, graph_context, hybrid_context
from .score import evaluate_scheme, load_synonyms, render_markdown
from .text import build_chunks, parse_docs


def _load_docs():
    return parse_docs(config.DOCS_DIR)


def _load_chunks():
    data = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
    return data


def _load_graph(docs):
    relations = json.loads(config.RELATIONS_PATH.read_text(encoding="utf-8"))
    return build_graph(relations, docs)


def cmd_build(args) -> None:
    docs = _load_docs()
    chunks = build_chunks(docs, config.MAX_CHUNK_CHARS)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.CHUNKS_PATH.write_text(
        json.dumps(
            {
                "max_chunk_chars": config.MAX_CHUNK_CHARS,
                "chunks": [
                    {"id": c.chunk_id, "doc": c.doc, "section": c.section, "text": c.text}
                    for c in chunks
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    graph = _load_graph(docs)
    graph_json = {
        "nodes": [
            {"id": n.id, "type": n.type, "name": n.name, "aliases": n.aliases}
            for n in graph.nodes.values()
        ],
        "edges": [
            {
                "subject": e.subject,
                "predicate": e.predicate,
                "object": e.object,
                "evidence": {"doc": e.doc, "section": e.section, "quote": e.quote},
            }
            for e in graph.edges
        ],
    }
    config.GRAPH_PATH.write_text(
        json.dumps(graph_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"docs={len(docs)} chunks={len(chunks)} nodes={len(graph.nodes)} edges={len(graph.edges)}")


def cmd_contexts(args) -> None:
    docs = _load_docs()
    graph = _load_graph(docs)
    raw = _load_chunks()
    from .text import Chunk

    chunks = [
        Chunk(chunk_id=c["id"], doc=c["doc"], section=c["section"], text=c["text"])
        for c in raw["chunks"]
    ]
    bm25 = BM25([c.text for c in chunks])
    questions = json.loads(config.QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]

    config.CONTEXTS_DIR.mkdir(parents=True, exist_ok=True)
    for scheme in config.SCHEMES:
        items = []
        for question in questions:
            if scheme == "bm25":
                ctx = bm25_context(question["question"], chunks, bm25, config.TOP_K)
            elif scheme == "graph":
                ctx = graph_context(graph, question["question"], config.HOPS)
            else:
                ctx = hybrid_context(
                    question["question"], chunks, bm25, graph, config.TOP_K, config.HOPS
                )
            items.append(
                {
                    "qid": question["id"],
                    "question": question["question"],
                    "context": ctx.text,
                    "citations": ctx.citations,
                    "chars": ctx.chars,
                }
            )
        path = config.CONTEXTS_DIR / f"{scheme}.json"
        path.write_text(
            json.dumps({"scheme": scheme, "items": items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"{scheme}: {path.name} ({sum(i['chars'] for i in items)} chars)")


def cmd_score(args) -> None:
    questions = json.loads(config.QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    synonyms = load_synonyms(config.SYNONYMS_PATH)
    results = {}
    for scheme in config.SCHEMES:
        answers_path = config.ANSWERS_DIR / f"answers.{scheme}.json"
        contexts_path = config.CONTEXTS_DIR / f"{scheme}.json"
        if not answers_path.exists():
            raise SystemExit(f"missing answers file: {answers_path}")
        answers = json.loads(answers_path.read_text(encoding="utf-8"))["answers"]
        contexts = json.loads(contexts_path.read_text(encoding="utf-8"))["items"]
        results[scheme] = evaluate_scheme(questions, answers, contexts, synonyms)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = render_markdown(results)
    (config.REPORTS_DIR / "results.md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)


def main() -> None:
    parser = argparse.ArgumentParser(prog="pgrag")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build").set_defaults(func=cmd_build)
    sub.add_parser("contexts").set_defaults(func=cmd_contexts)
    sub.add_parser("score").set_defaults(func=cmd_score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
