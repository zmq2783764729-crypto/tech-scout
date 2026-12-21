"""独立论文评测的离线汇总；检索覆盖与有依据的正确回答分别统计。"""

from collections import Counter
import csv
import json
from pathlib import Path
import re
from statistics import mean


def norm(text):
    return " ".join(text.split())


def retrieval_score(case, hits):
    if case["kind"] == "missing":
        return None
    refs = case["evidence"]
    found = [any(hit["source"] == ref["source"] and norm(ref["quote"]) in norm(hit["text"]) for hit in hits) for ref in refs]
    first = next((rank for rank, hit in enumerate(hits, 1)
                  if any(hit["source"] == ref["source"] and norm(ref["quote"]) in norm(hit["text"]) for ref in refs)), None)
    return {"found": sum(found), "total": len(refs), "coverage": sum(found) / len(refs),
            "mrr": 1 / first if first else 0, "missing_units": [r["unit"] for r, ok in zip(refs, found) if not ok]}


def findings(row):
    body = row.get("report", {}).get("markdown", "").split("\n\n## 资料来源", 1)[0].split("\n\n## 限制与待解决问题", 1)[0]
    result = []
    for line in body.splitlines():
        if line.startswith("- "):
            ids = re.findall(r"\[(E-[^\]\s]+)\]", line)
            result.append({"text": re.sub(r"\[(E-[^\]\s]+)\]", "", line[2:]).strip(), "ids": ids})
    return result


def percentile(values, quantile):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * quantile
    left = int(position)
    right = min(left + 1, len(values) - 1)
    return values[left] + (values[right] - values[left]) * (position - left)


def ratio(a, b):
    return f"{a}/{b} ({a / b:.1%})" if b else "—"


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def token_total(events, key="total_tokens"):
    if not events:
        return "0"
    values = [(event.get("usage") or {}).get(key) for event in events]
    known = sum(value for value in values if value is not None)
    unknown = sum(value is None for value in values)
    return f"{known:,}" + (f" + {unknown} 次未知" if unknown else "")


def write_report(directory):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    rows = read_lines(directory / "results.jsonl")
    if len({(r["case"]["id"], r["group"]) for r in rows}) != len(rows):
        raise ValueError("结果含重复题号/组别，请保留各次运行记录，不合并覆盖")
    reviews = {r["id"]: r for r in read_lines(directory / "review.jsonl")}
    c_rows = [r for r in rows if r["group"] == "C"]
    for row in c_rows:
        review = reviews.get(row["case"]["id"])
        if review:
            if len(review["findings"]) != len(findings(row)):
                raise ValueError(f"{row['case']['id']} 的核对条目数与回答不一致")
            if any(type(f[key]) is not bool for f in review["findings"] for key in ("supported", "citation_supported")):
                raise ValueError("支持度核对必须完整填写布尔值")
    lines = ["# TechScout 论文 RAG 实测报告", "", f"运行目录：`{directory.name}`。",
             f"语料：`{config['collection']}`，{sum(config['chunks'].values())} 块；{config['chunks']}。",
             f"向量维度 {config['dimension']}；Embedding 自检余弦相似度 {config['embedding_probe_cosine']:.6f}。",
             f"模型配置：`{config['models']}`。代码指纹 `{config['code_sha256'][:16]}`，题库指纹 `{config['cases_sha256'][:16]}`。",
             "联网关闭；C 强制使用当前快速 RAG，跳过 Planner/Direct/Reviewer/Writer。无参数调优后再复测。", "",
             "## 检索配对结果", "",
             "A 为同次向量召回的前三条，B 为同一候选的重排前三条。下表排除缺失题；B 降级不当作成功重排。",
             "| 分组 | 实验 | 有效有答案题 | 证据覆盖@3（宏平均） | 命中单元 | MRR@3 |", "| --- | --- | --- | --- | --- | --- |"]
    for split in ("dev", "test", "all"):
        for group in ("A", "B"):
            selected = [r for r in rows if r["group"] == group and (split == "all" or r["case"]["split"] == split)]
            scores = [retrieval_score(r["case"], r["hits"]) for r in selected if r["status"] == "ok" and r["case"]["kind"] != "missing"]
            planned = sum(r["case"]["kind"] != "missing" for r in selected)
            if scores:
                lines.append(f"| {split} | {group} | {len(scores)}/{planned} | {mean(s['coverage'] for s in scores):.1%} | {sum(s['found'] for s in scores)}/{sum(s['total'] for s in scores)} | {mean(s['mrr'] for s in scores):.3f} |")
    lines += ["", "## 当前自主 RAG", "",
              "C 可多次检索，每次 top_k 可变；并集覆盖不等同于单次 Recall@3。支持度按每条研究发现核对：其中任一事实无依据则整条不算全支持。",
              "核对来源为本对话助手逐题对照输出和实际上下文，未经过独立人工复核，也未运行 Ragas 自动裁判。", "",
              "| 分组 | 已记录/计划 | 运行成功 | 证据并集覆盖（宏平均） | 正文引用 ID 有效 | 有答案题完整正确 | 缺失题正确处理 | 有答案却标不足 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for split, planned in (("dev", 8), ("test", 16), ("all", 24)):
        selected = [r for r in c_rows if split == "all" or r["case"]["split"] == split]
        ok = [r for r in selected if r["status"] != "error"]
        positive = [r for r in selected if r["case"]["kind"] != "missing"]
        missing = [r for r in selected if r["case"]["kind"] == "missing"]
        scores = [retrieval_score(r["case"], list(r.get("evidence", {}).values())) for r in positive if r["status"] != "error"]
        ids = [(r, {key for f in findings(r) for key in f["ids"]}) for r in ok]
        valid = sum(sum(key in r.get("evidence", {}) for key in keys) for r, keys in ids)
        total_ids = sum(len(keys) for _, keys in ids)
        complete = sum(reviews.get(r["case"]["id"], {}).get("answer_score") == 2 for r in positive)
        correct_missing = sum(reviews.get(r["case"]["id"], {}).get("missing_correct") is True for r in missing)
        reviewed = sum(r["case"]["id"] in reviews for r in selected)
        coverage = f"{mean(s['coverage'] for s in scores):.1%}" if scores else "—"
        complete_text = ratio(complete, len(positive)) if reviewed == len(selected) and selected else "待核对"
        missing_text = ratio(correct_missing, len(missing)) if reviewed == len(selected) and selected else "待核对"
        lines.append(f"| {split} | {len(selected)}/{planned} | {ratio(len(ok), len(selected))} | {coverage} | {ratio(valid, total_ids)} | {complete_text} | {missing_text} | {ratio(sum(r['status'] == 'insufficient_evidence' for r in positive), len(positive))} |")
    all_findings = [f for review in reviews.values() for f in review["findings"]]
    lines += ["", f"已逐题核对 {len(reviews)}/{len(c_rows)} 份回答。条目全支持率：{ratio(sum(f['supported'] for f in all_findings), len(all_findings))}；引用支持率：{ratio(sum(f['citation_supported'] for f in all_findings), len(all_findings))}。", "",
              "技术失败不从答题成功率中隐去；证据覆盖与支持度仅对有实际结果的对应对象统计。ID 有效只证明来源可定位，不能代替语义核对。", "", "## 耗时与调用用量", ""]
    times = [r["seconds"] for r in c_rows if r["status"] != "error"]
    if times:
        lines += [f"C 完整请求 P50：{percentile(times, .5):.2f} 秒；P95：{percentile(times, .95):.2f} 秒（小样本观察值，非生产 SLA）。",
                  f"第一份 C 请求：{times[0]:.2f} 秒，单独保留冷启动影响。",
                  f"C 总查询数：{sum(len(r.get('queries', [])) for r in c_rows)}；实际工具调用：{sum(len(r.get('tool_calls', [])) for r in c_rows)}。"]
    lines += ["", "| 范围 | SDK 逻辑调用 | 输入 Token | 输出 Token | 总 Token |", "| --- | --- | --- | --- | --- |"]
    for group, category in (("A", "embedding"), ("B", "rerank"), ("C", "llm"), ("C", "embedding"), ("C", "rerank")):
        events = [e for r in rows if r["group"] == group for e in r.get("usage", []) if e["category"] == category]
        adapted = [{**e, "usage": {**(e.get("usage") or {}),
                    "input_tokens": (e.get("usage") or {}).get("prompt_tokens", (e.get("usage") or {}).get("input_tokens")),
                    "output_tokens": (e.get("usage") or {}).get("completion_tokens", (e.get("usage") or {}).get("output_tokens"))}} for e in events]
        lines.append(f"| {group} / {category} | {len(events)} | {token_total(adapted, 'input_tokens')} | {token_total(adapted, 'output_tokens')} | {token_total(events)} |")
    lines += ["", "用量未返回时显示未知，不按 0 计算。未换算金额；初始化的向量一致性检查另存 config，不计入上表。SDK 内部网络重试未单独计为逻辑调用。A/B 只报告共享召回与额外重排分量，不把缓存耗时当成在线耗时。", "", "## 逐题记录", ""]
    with (directory / "review.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["id", "split", "kind", "status", "answer_score", "missing_correct", "notes"])
        writer.writeheader()
        for row in c_rows:
            case, review = row["case"], reviews.get(row["case"]["id"], {})
            writer.writerow({"id": case["id"], "split": case["split"], "kind": case["kind"], "status": row["status"],
                             "answer_score": review.get("answer_score"), "missing_correct": review.get("missing_correct"), "notes": review.get("notes", "待核对")})
            lines += [f"### {case['id']} · {case['split']} · {row['status']}", "", case["question"], "",
                      f"参考要点：{case['expected']}", "", row.get("report", {}).get("markdown", row.get("error", "")), "",
                      f"工具：`{row.get('tool_calls', [])}`。", f"核对：{review.get('notes', '待核对')}。", ""]
    degraded = [r["case"]["id"] for r in rows if r["status"] in ("error", "degraded")]
    lines += ["## 失败与降级", "", ", ".join(degraded) if degraded else "本轮没有技术失败或 B 组重排序降级。", ""]
    if (directory / "analysis.md").exists():
        lines += [(directory / "analysis.md").read_text(encoding="utf-8")]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("报告：", directory / "report.md", flush=True)
    return rows
