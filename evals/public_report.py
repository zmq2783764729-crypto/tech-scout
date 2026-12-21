"""只读取冻结结果，生成汇总；不再调用任何外部模型。"""

from collections import Counter
import json

import numpy as np

from evals.paper_report import findings
from evals.paper_run import save
from evals.public_data import DIRECTORY, ROOT
from evals.public_metrics import paired_interval, parent_ranking, score
from evals.public_run import load_rows


def aggregate(rows):
    result = {}
    for method in sorted({name for row in rows for name in row["scores"]}):
        values = [r["scores"].get(method) for r in rows]
        values = [value for value in values if value is not None]
        if values:
            result[method] = {"n": len(values), **{key: float(np.mean([r[key] for r in values])) for key in values[0]}}
    return result


def quantiles(values):
    return {"n": len(values), "p50": float(np.quantile(values, .5)), "p95": float(np.quantile(values, .95))} if values else {}


def build():
    summary = {"manifest": json.loads((DIRECTORY / "manifest.json").read_text(encoding="utf-8")),
               "selection": json.loads((DIRECTORY / "train_selection.json").read_text(encoding="utf-8")), "datasets": {}}
    for dataset in ["scifact", "qasper"]:
        directory = DIRECTORY / dataset
        rows = load_rows(directory / "retrieval.jsonl")
        candidates = load_rows(directory / "candidates.jsonl")
        cases = {c["id"]: c for c in load_rows(directory / "cases.jsonl")}
        parents = {d["id"]: d["parent"] for d in load_rows(directory / "documents.jsonl")}
        expected = {c["id"] for c in cases.values() if c["split"] == "test"}
        if len(rows) != len(expected) or {r["id"] for r in rows} != expected:
            raise ValueError(f"{dataset} 检索题目未完整完成或包含重复")
        # 以物理 chunk 截断再映射 gold 段落；保留原始运行日志，评分可离线复核。
        for row in rows:
            case = cases[row["id"]]
            row["scores"] = {method: score(parent_ranking(ranking, parents), case["gold"], case["references"])
                             for method, ranking in row["rankings"].items()}
        save(directory / "scored_retrieval.json", {"metric_version": "physical-chunk-cutoff-v1.1", "rows": rows})
        test_candidates = [r for r in candidates if cases[r["id"]]["split"] == "test"]
        stats = {"retrieval_rows": len(rows), "metrics": aggregate(rows),
                 "ann_overlap@100": float(np.mean([r["ann_overlap@100"] for r in test_candidates])) if test_candidates else None,
                 "paired": {}, "timing": {}, "rerank_failures": Counter()}
        for method in ["dense20_rerank", "hybrid20_rerank", "hybrid50_rerank"]:
            calls = [r["rerank_calls"][method] for r in rows if method in r["rerank_calls"]]
            stats["timing"][method] = quantiles([c["seconds"] for c in calls])
            stats["rerank_failures"][method] = sum(not c["success"] for c in calls)
        stats["timing"]["milvus"] = quantiles([r["timing"]["milvus"] for r in test_candidates])
        stats["timing"]["bm25"] = quantiles([r["timing"]["bm25"] for r in test_candidates])
        for before, after, metric in [("dense", "hybrid", "recall@20"), ("dense20_rerank", "hybrid20_rerank", "recall@3"),
                                      ("hybrid20_rerank", "hybrid50_rerank", "recall@3"),
                                      ("dense", "dense20_rerank", "recall@3"),
                                      ("dense20_rerank", "hybrid50_rerank", "recall@3"),
                                      ("dense", "dense20_rerank", "ndcg@10")]:
            key = f"{before}->{after}:{metric}"
            values = [r["scores"][after][metric] - r["scores"][before][metric] for r in rows
                      if r["scores"].get(before) and r["scores"].get(after)]
            stats["paired"][key] = paired_interval(values)
        stats["by_kind"] = {kind: aggregate([r for r in rows if r["kind"] == kind]) for kind in sorted({r["kind"] for r in rows})}
        summary["datasets"][dataset] = stats

    generations = load_rows(DIRECTORY / "qasper/generation.jsonl")
    cases = {c["id"]: c for c in load_rows(DIRECTORY / "qasper/cases.jsonl")}
    if len(generations) != len(cases) or {r["id"] for r in generations} != set(cases):
        raise ValueError("QASPER 生成题目未完整完成或包含重复")
    good = [row for row in generations if row["success"]]
    missing = [r for r in generations if cases[r["id"]]["kind"] == "unanswerable"]
    answerable = [r for r in generations if cases[r["id"]]["gold"]]
    claims = [(finding, row) for row in good for finding in findings(row)]
    ids = [(key, row) for finding, row in claims for key in finding["ids"]]
    gen = {"total": len(generations), "success": len(good), "timing": quantiles([r["seconds"] for r in generations]),
           "query_count": sum(len(r["queries"]) for r in generations),
           "tool_count": sum(len(r["tools"]) for r in generations),
           "unanswerable_count": len(missing),
           "unanswerable_no_findings": sum(r["success"] and not findings(r) for r in missing),
           "unanswerable_insufficient_status": sum(r.get("report", {}).get("status") == "insufficient_evidence" for r in missing),
           "answerable_no_findings": sum(r["success"] and not findings(r) for r in answerable),
           "answerable_completed_status": sum(r.get("report", {}).get("status") == "completed" for r in answerable),
           "answerable_union_recall": float(np.mean([r["union_score"]["recall@50"] if r["union_score"] else 0 for r in answerable])) if answerable else None,
           "claim_count": len(claims), "citation_count": len(ids),
           "valid_citations": sum(key in {e["evidence_id"] for e in row["retrieved"]} for key, row in ids),
           "rerank_failures": sum(not query["rerank"]["success"] for row in generations for query in row["queries"])}
    summary["generation"] = gen
    audit = json.loads((ROOT / "evals/public_audit.json").read_text(encoding="utf-8"))
    reviewed = {r["id"]: r for r in audit["cases"]}
    if set(reviewed) != {r["id"] for r in generations if r["audit"]}:
        raise ValueError("审阅样本与事前抽样不一致")
    for row in generations:
        if row["audit"]:
            review = reviewed[row["id"]]
            if len(review["supported"]) != len(findings(row)) or len(review["citation_supported"]) != len(findings(row)):
                raise ValueError("审阅发现条数不一致")
    summary["audit"] = {"reviewer": audit["reviewer"], "n": len(reviewed),
                        "answerable_n": sum("answer_score" in r for r in reviewed.values()),
                        "fully_correct": sum(r.get("answer_score") == 2 for r in reviewed.values()),
                        "partly_correct": sum(r.get("answer_score") == 1 for r in reviewed.values()),
                        "incorrect": sum(r.get("answer_score") == 0 for r in reviewed.values()),
                        "label_disputes": sum(r.get("label_dispute", False) for r in reviewed.values()),
                        "unanswerable_handled": sum(r.get("unanswerable_handling", False) for r in reviewed.values()),
                        "claims": sum(len(r["supported"]) for r in reviewed.values()),
                        "supported_claims": sum(sum(r["supported"]) for r in reviewed.values()),
                        "citation_supported_claims": sum(sum(r["citation_supported"]) for r in reviewed.values())}
    events = load_rows(DIRECTORY / "api_events.jsonl")
    summary["api"] = {category: {"calls": len(group := [e for e in events if e["category"] == category]),
                                "failures": sum(not e["success"] for e in group),
                                "known_total_tokens": sum((e.get("usage") or {}).get("total_tokens", 0) for e in group),
                                "unknown_usage_calls": sum(not e.get("usage") for e in group)}
                      for category in ["embedding", "rerank", "llm"]}
    save(DIRECTORY / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build()
