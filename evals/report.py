"""将逐题结果转为可复核的报告。覆盖率按标注片段计，语义正确性留给人工。"""

from collections import defaultdict
import json
import re
from statistics import median

from evals.dataset import Case
from agent.schemas import Evidence


def score(row):
    case = Case.model_validate(row["case"])
    hits = {key: Evidence.model_validate(value) for key, value in row["evidence"].items()}
    body = row["body"]
    if row["route"] == "agents":
        body = body.split("\n## 限制与待解决问题", 1)[0].split("\n## 审核备注", 1)[0]
    cited = set(re.findall(r"\[\s*(?:证据ID[：:]\s*)?(E-[^\]\s]+)\s*\]", body))
    valid = cited.intersection(hits)
    return {
        "expected": len(case.evidence),
        "found": sum(ref.found_in(hits.values()) for ref in case.evidence),
        "cited": sum(ref.found_in([hits[key] for key in valid]) for ref in case.evidence),
        "ids": len(cited),
        "valid": len(valid),
        "invalid": sorted(cited - valid),
    }


def ratio(n, d):
    return f"{n}/{d} ({n / d:.0%})" if d else "—"


def summarize(rows):
    valid = [row for row in rows if "error" not in row]
    if not valid:
        return [f"0/{len(rows)}"] + ["—"] * 7
    scores = [score(row) for row in valid]

    def total(key):
        return sum(item[key] for item in scores)

    def tokens(key):
        values = [row[key] for row in valid]
        return str(sum(values)) if None not in values else "未知"

    retrieval_only = rows[0]["route"] == "retrieve"
    return [
        f"{len(valid)}/{len(rows)}",
        ratio(total("found"), total("expected")),
        "—" if retrieval_only else ratio(total("cited"), total("expected")),
        ratio(total("valid"), total("ids")),
        f"{median(row['seconds'] for row in valid):.2f}",
        str(sum(row["llm_calls"] for row in valid)),
        tokens("llm_tokens"), tokens("embedding_tokens"),
    ]


def detail(row):
    case = Case.model_validate(row["case"])
    lines = [f"### {case.id} · {row['route']} · {case.question}", ""]
    if "error" in row:
        return lines + [f"本次调用失败，{row['error']}。", ""]
    metrics = score(row)
    lines += [f"{row['status']}，用时 {row['seconds']} 秒，查询 {len(row['queries'])} 次。", ""]
    if case.expected:
        lines += [f"应答要点为 {case.expected}", ""]
    if case.missing:
        lines += [f"需说明的缺口为 {case.missing}", ""]
    if row["body"]:
        lines += ["**模型回答**", "", *["> " + line for line in row["body"].splitlines()], ""]
    if metrics["invalid"]:
        lines += ["无法定位的引用 ID 有 " + "、".join(metrics["invalid"]), ""]
    lines += ["**原文定位**", ""]
    for ref in case.evidence:
        matches = [f"{key} ({hit['locator']})" for key, hit in row["evidence"].items()
                   if hit["source"] == ref.source and ref.quote in hit["text"]]
        lines.append(f"- {ref.source}「{ref.quote}」 · {', '.join(matches) or '未召回'}")
    if not case.evidence:
        lines.append("- 题库中没有可回答此题的原文，不计入覆盖率。")
    if row["route"] != "retrieve":
        lines += ["", "人工核对 ☐ 关键点完整　☐ 引用支持结论　☐ 未编造缺失信息"]
    return lines + [""]


def gap_summary(rows):
    agents = [row for row in rows if row["route"] == "agents" and "error" not in row]
    if not agents:
        return []
    gaps = [row for row in agents if row["case"]["missing"]]
    sufficient = [row for row in agents if not row["case"]["missing"]]
    flagged = [row for row in agents if row["status"] == "insufficient_evidence"]
    correct = sum(bool(row["case"]["missing"]) for row in flagged)
    extras = [row["case"]["id"] for row in flagged if not row["case"]["missing"]]
    return [
        "", "## 多 Agent 的资料缺口判断", "",
        f"- 标注有缺口且报告提示不足的题目占 {ratio(correct, len(gaps))}。",
        f"- 资料足够却被报告标为不足的题目占 {ratio(len(extras), len(sufficient))}。"
        + ("涉及 " + "、".join(extras) + "。" if extras else ""),
        "- 这里只对照原始问题与报告状态。缺口是否说对、回答是否切题还需核对正文。普通 RAG 没有结构化状态。", "",
    ]


def paired_summary(rows):
    completed = {route: {r["case"]["id"]: r for r in rows if r["route"] == route and "error" not in r}
                 for route in ("rag", "agents")}
    common = sorted(completed["rag"].keys() & completed["agents"].keys())
    if not common:
        return []
    lines = [
        "", "## 两条路线均成功的题目", "",
        f"对比范围为 {', '.join(common)}，共 {len(common)} 题。", "",
        "| 路线 | 查询次数 | LLM 调用 | LLM Token | 中位耗时（秒） |",
        "| --- | --- | --- | --- | --- |",
    ]
    for route, by_id in completed.items():
        matched = [by_id[key] for key in common]
        queries = sum(len(row["queries"]) for row in matched)
        tokens = [row["llm_tokens"] for row in matched]
        usage = sum(tokens) if None not in tokens else "未知"
        seconds = median(row["seconds"] for row in matched)
        calls = sum(row["llm_calls"] for row in matched)
        lines.append(f"| {route} | {queries} | {calls} | {usage} | {seconds:.2f} |")
    return lines + [""]


def case_table(rows):
    lines = [
        "## 逐题对照", "",
        "| 题号 | 路线 | 已召回片段 | 已引用片段 | 检索次数 | LLM Token | 耗时（秒） | 结果 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        label = f"| {row['case']['id']} | {row['route']} |"
        if "error" in row:
            queries = len(row["queries"]) if "queries" in row else "—"
            tokens = row.get("llm_tokens")
            lines.append(f"{label} — | — | {queries} | {tokens if tokens is not None else '未知'} "
                         f"| {row.get('seconds', '—')} | {row['error']} |")
            continue
        s = score(row)
        cited = ratio(s["cited"], s["expected"]) if row["route"] != "retrieve" else "—"
        tokens = row["llm_tokens"] if row["llm_tokens"] is not None else "未知"
        lines.append(f"{label} {ratio(s['found'], s['expected'])} | {cited} | {len(row['queries'])} "
                     f"| {tokens} | {row['seconds']} | {row['status']} |")
    return lines + ["", "## 答案和标注原文", ""]


def write_report(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("尚未保存任何结果")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["route"]].append(row)
    config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
    expected = len(config["cases"]) * (2 if config["mode"] == "compare" else 1)
    lines = [
        "# TechScout 评测结果", "",
        f"本次已记录 {len(rows)}/{expected} 次运行，使用集合 `{config['collection']}`。", "",
        "| 路线 | 成功/已记录 | 召回覆盖 | 正文引用覆盖 | 引用 ID 有效 | 中位耗时（秒） | LLM 调用 | LLM Token | 查询向量 Token |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for route, group in grouped.items():
        lines.append("| " + " | ".join([route, *summarize(group)]) + " |")
    lines.extend(paired_summary(rows))
    lines.extend(gap_summary(rows))
    print("\n".join(lines))
    lines += [
        "", "统计只包括成功运行，耗时和 Token 不含建库。缺少用量时显示未知。"
        "各题按文件名和完整标注片段匹配。多次检索取并集，包括补查。"
        "正文引用覆盖只检查被引用的块中能否找到标注，引用 ID 按每题去重。"
        "两项都不能代替逐条核对原文和结论。", "",
    ]
    lines.extend(case_table(rows))
    for row in rows:
        lines.extend(detail(row))
    report = path.with_name("report.md")
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告已保存到 {report}")
    return len(rows) == expected and all("error" not in row for row in rows)
