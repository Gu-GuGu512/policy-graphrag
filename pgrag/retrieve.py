from dataclasses import dataclass

from .bm25 import BM25
from .graph import Graph
from .text import Chunk


@dataclass
class RetrievedContext:
    text: str
    citations: list[str]
    chars: int


def _format_chunk(chunk: Chunk) -> str:
    return f"[{chunk.doc}#{chunk.section}]\n{chunk.text}"


def _bm25_select(question: str, chunks: list[Chunk], bm25: BM25, k: int) -> list[Chunk]:
    return [chunks[i] for i, _ in bm25.search(question, k)]


def bm25_context(
    question: str, chunks: list[Chunk], bm25: BM25, k: int
) -> RetrievedContext:
    selected = _bm25_select(question, chunks, bm25, k)
    text = "\n\n".join(_format_chunk(c) for c in selected)
    citations = [f"{c.doc}#{c.section}" for c in selected]
    return RetrievedContext(text=text, citations=citations, chars=len(text))


def graph_context(graph: Graph, question: str, hops: int) -> RetrievedContext:
    seeds = graph.link(question)
    if not seeds:
        return RetrievedContext(text="", citations=[], chars=0)
    node_ids, edge_idxs = graph.subgraph(seeds, hops)

    entities = [graph.nodes[n].name for n in node_ids]
    relations = [graph.edge_line(i) for i in edge_idxs]
    section_keys = graph.evidence_sections(edge_idxs)

    parts = [
        "【实体】" + "；".join(entities),
        "【关系】",
        *relations,
        "【原文】",
    ]
    for key in section_keys:
        parts.append(f"[{key}]\n{graph.section_text(key)}")
    text = "\n".join(parts)
    return RetrievedContext(text=text, citations=section_keys, chars=len(text))


def hybrid_context(
    question: str, chunks: list[Chunk], bm25: BM25, graph: Graph, k: int, hops: int
) -> RetrievedContext:
    selected = _bm25_select(question, chunks, bm25, k)
    gr = graph_context(graph, question, hops)

    citations: list[str] = []
    for chunk in selected:
        key = f"{chunk.doc}#{chunk.section}"
        if key not in citations:
            citations.append(key)
    for key in gr.citations:
        if key not in citations:
            citations.append(key)

    parts = [_format_chunk(chunk) for chunk in selected]
    bm_keys = {f"{c.doc}#{c.section}" for c in selected}
    extra = [key for key in gr.citations if key not in bm_keys]
    if extra:
        parts.append("【图谱补充原文】")
        for key in extra:
            parts.append(f"[{key}]\n{graph.section_text(key)}")
    text = "\n\n".join(parts)
    return RetrievedContext(text=text, citations=citations, chars=len(text))
