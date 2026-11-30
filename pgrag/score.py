import json
from statistics import mean

from .text import normalize


def load_synonyms(path) -> dict[str, list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        point: [normalize(v) for v in variants] + [normalize(point)]
        for point, variants in raw["synonyms"].items()
    }


def hit_point(answer: str, point: str, synonyms: dict[str, list[str]]) -> bool:
    norm = normalize(answer)
    return any(variant and variant in norm for variant in synonyms.get(point, [normalize(point)]))


def score_answer(question: dict, answer: dict, synonyms) -> dict:
    hits = [hit_point(answer.get("answer", ""), p, synonyms) for p in question["gold_points"]]
    gold_keys = {f"{e['doc']}#{e['section']}" for e in question["gold_evidence"]}
    cited = {normalize(c) for c in answer.get("citations", [])}
    gold_norm = {normalize(k) for k in gold_keys}
    if gold_keys:
        precision = len(cited & gold_norm) / len(cited) if cited else 0.0
        recall = len(cited & gold_norm) / len(gold_norm)
    else:
        precision = recall = None
    return {
        "qid": question["id"],
        "type": question["type"],
        "points_hit": sum(hits),
        "points_total": len(hits),
        "hit_rate": round(sum(hits) / len(hits), 6),
        "complete": all(hits),
        "citation_precision": round(precision, 6) if precision is not None else None,
        "citation_recall": round(recall, 6) if recall is not None else None,
        "refused": bool(answer.get("refused")),
    }


def evidence_metrics(question: dict, context: dict) -> tuple[float | None, float | None]:
    if question["type"] == "refusal":
        return None, None
    gold = {normalize(f"{e['doc']}#{e['section']}") for e in question["gold_evidence"]}
    got = {normalize(c) for c in context.get("citations", [])}
    recall = len(got & gold) / len(gold)
    precision = len(got & gold) / len(got) if got else 0.0
    return round(recall, 6), round(precision, 6)


def aggregate(rows: list[dict], context_chars: dict[str, int]) -> dict:
    def summarize(subset: list[dict]) -> dict:
        if not subset:
            return {}
        precisions = [r["citation_precision"] for r in subset if r["citation_precision"] is not None]
        recalls = [r["citation_recall"] for r in subset if r["citation_recall"] is not None]
        evidence_recalls = [r["evidence_recall"] for r in subset if r["evidence_recall"] is not None]
        evidence_precisions = [
            r["evidence_precision"] for r in subset if r["evidence_precision"] is not None
        ]
        chars = [context_chars[r["qid"]] for r in subset if r["qid"] in context_chars]
        return {
            "questions": len(subset),
            "point_hit_rate": round(mean(r["hit_rate"] for r in subset), 6),
            "complete_rate": round(mean(1.0 if r["complete"] else 0.0 for r in subset), 6),
            "citation_precision": round(mean(precisions), 6) if precisions else None,
            "citation_recall": round(mean(recalls), 6) if recalls else None,
            "evidence_recall": round(mean(evidence_recalls), 6) if evidence_recalls else None,
            "evidence_precision": round(mean(evidence_precisions), 6)
            if evidence_precisions
            else None,
            "avg_context_tokens": round(mean(chars) / 3, 1) if chars else 0.0,
        }

    by_type = {}
    for qtype in ("single", "multi", "aggregate", "refusal"):
        by_type[qtype] = summarize([r for r in rows if r["type"] == qtype])
    return {"overall": summarize(rows), "by_type": by_type}


def evaluate_scheme(questions, answers, contexts, synonyms) -> dict:
    by_qid = {a["qid"]: a for a in answers}
    context_by_qid = {c["qid"]: c for c in contexts}
    context_chars = {c["qid"]: c["chars"] for c in contexts}
    rows = []
    for question in questions:
        answer = by_qid.get(question["id"])
        if answer is None:
            raise ValueError(f"missing answer for {question['id']}")
        row = score_answer(question, answer, synonyms)
        row["evidence_recall"], row["evidence_precision"] = evidence_metrics(
            question, context_by_qid[question["id"]]
        )
        rows.append(row)
    result = aggregate(rows, context_chars)
    result["per_question"] = rows
    return result


def render_markdown(results: dict) -> str:
    lines = [
        "| 方案 | 要点命中率 | 完全命中率 | 引用 P | 引用 R | 证据召回 | 证据精确 | 拒答准确率 | 平均上下文 token |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for scheme, result in results.items():
        overall = result["overall"]
        refusal = result["by_type"].get("refusal", {})
        lines.append(
            "| {scheme} | {hit:.1%} | {complete:.1%} | {p} | {r} | {er} | {ep} | {refusal} | {tokens:.0f} |".format(
                scheme=scheme,
                hit=overall["point_hit_rate"],
                complete=overall["complete_rate"],
                p=_fmt_pct(overall["citation_precision"]),
                r=_fmt_pct(overall["citation_recall"]),
                er=_fmt_pct(overall["evidence_recall"]),
                ep=_fmt_pct(overall["evidence_precision"]),
                refusal=_fmt_pct(refusal.get("point_hit_rate")),
                tokens=overall["avg_context_tokens"],
            )
        )
    return "\n".join(lines)


def _fmt_pct(value) -> str:
    return "—" if value is None else f"{value:.1%}"
