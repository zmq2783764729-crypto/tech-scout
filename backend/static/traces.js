import { api } from "./api.js";

const get = id => document.getElementById(id);
const dialog = get("traces-dialog");
const body = get("traces-body");
const labels = {
  research: "深入研究", rag: "快速 RAG", direct: "通用回答", clarify: "问题澄清",
  paper_import: "论文导入", document_import: "文件导入",
  planner: "规划", researcher: "研究", reviewer: "审核", writer: "写作",
  "memory.history": "加载会话记忆", "memory.preferences": "提取偏好", "history.save": "保存问答",
  "rag.ingest": "文档入库", "rag.chunk": "解析与分块", "milvus.search": "向量召回",
  "milvus.upsert": "写入向量", "rag.rewrite": "多查询改写", embed: "向量化", rerank: "重排序",
  "arxiv.lookup": "查询 arXiv 论文", "arxiv.download": "下载 arXiv 论文",
  "openalex.lookup": "查询 OpenAlex 期刊论文", "openalex.download": "下载期刊论文",
  completed: "完成", insufficient_evidence: "证据不足", needs_clarification: "待澄清",
  indexed: "已入库", duplicate: "已去重", pass: "通过", research_again: "补查", insufficient: "证据不足",
};
let generation = 0;
const selectionLabels = {
  gap: "明显分差", close: "相近分数扩展", base: "默认数量", budget: "正文预算截断",
  fixed: "固定数量", no_score: "分数不可用", fallback: "向量顺序回退",
};

function node(tag, text, className = "") {
  const item = document.createElement(tag);
  item.className = className;
  item.textContent = text;
  return item;
}

const duration = ms => ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Math.ceil(ms) + " ms";
const time = row => new Date(row.created_at).toLocaleString("zh-CN", {
  month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
});
const title = row => row.operation === "research" ? labels[row.route] || "研究请求" : labels[row.operation];
const tokens = row => row.model_calls && row.missing_usage === row.model_calls
  ? "未返回" : row.tokens.toLocaleString() + (row.missing_usage ? "（部分）" : "");
const money = row => row.cost_usd == null ? "未计价" :
  (row.cost_usd > 0 && row.cost_usd < 0.000001 ? "< $0.000001" : "$" + row.cost_usd.toFixed(6))
  + (row.unpriced ? "（部分）" : "");

function metrics(items) {
  const group = node("div", "", "trace-metrics");
  for (const [label, value] of items) {
    const item = node("div", "");
    item.append(node("small", label), node("strong", value));
    group.append(item);
  }
  return group;
}

function badge(row) {
  if (row.status === "error") return node("span", "失败", "status-badge trace-error");
  const label = labels[row.outcome] || "完成";
  const partial = row.step_errors || row.outcome === "insufficient_evidence";
  return node("span", label + (row.step_errors ? " · 有异常" : ""), "status-badge " + (partial ? "partial" : "complete"));
}

function renderList(rows) {
  if (!rows.length) {
    body.append(node("p", "还没有运行记录。试着提问或导入一份文档，完成后在这里查看。", "knowledge-empty"));
    return;
  }
  const times = rows.map(r => r.duration_ms).sort((a, b) => a - b);
  const failures = rows.filter(r => r.status === "error").length;
  const calls = rows.reduce((sum, r) => sum + r.model_calls, 0);
  const missing = rows.reduce((sum, r) => sum + r.missing_usage, 0);
  const total = rows.reduce((sum, r) => sum + r.tokens, 0);
  body.append(metrics([
    ["最近运行", rows.length + " 次"], ["失败次数", failures],
    ["P95 耗时", duration(times[Math.ceil(rows.length * 0.95) - 1])],
    ["已知 Token", tokens({ model_calls: calls, missing_usage: missing, tokens: total })],
  ]));
  body.append(node("p", "展示本账号最近 30 次研究和导入。选择一条记录查看各步骤耗时。", "section-description"));
  for (const row of rows) {
    const line = node("button", "", "trace-row");
    const name = node("span", title(row));
    name.append(node("small", time(row) + "  ·  " + row.trace_id.slice(0, 8)));
    line.append(name, badge(row), node("span", duration(row.duration_ms)), node("span", "›"));
    line.onclick = () => openTraces(row.trace_id);
    body.append(line);
  }
}

function renderTrace(row) {
  const heading = node("div", "", "section-title");
  heading.append(node("h3", title(row)), badge(row), node("small", time(row)));
  body.append(heading, node("code", row.trace_id, "trace-id"), metrics([
    ["总耗时", duration(row.duration_ms)], ["模型调用", row.model_calls + " 次"],
    ["已知 Token", tokens(row)], ["预估费用 · USD", money(row)],
  ]));
  const notes = [`工具调用 ${row.tool_calls} 次，失败 ${row.tool_errors} 次。`];
  if (row.missing_usage) notes.push(`${row.missing_usage} 次调用未返回用量。`);
  if (row.unpriced) notes.push(`${row.unpriced} 次调用缺少用量或单价，未计入费用。`);
  if (row.warnings) notes.push(`报告包含 ${row.warnings} 条提示。`);
  if (row.error) notes.push(`HTTP ${row.http_status} · ${row.error}`);
  body.append(node("p", notes.join(" "), "section-description"));
  body.append(node("h3", "执行时间线"), node("p", "横条表示起止时间，包含子步骤。并行任务的耗时会重叠。", "section-description"));

  const depth = new Map();
  for (const step of row.steps) {
    const level = step.parent ? (depth.get(step.parent) || 0) + 1 : 0;
    depth.set(step.id, level);
    const line = node("div", "", "trace-step");
    const info = node("div", "");
    info.style.paddingLeft = Math.min(level, 4) * 10 + "px";
    let name = !step.parent ? "总计" : labels[step.name] || step.name;
    if (step.kind === "generation" && step.name !== "rerank") name += " · 模型";
    if (step.task) name += " #" + step.task;
    if (step.retry) name += " · 补查 " + step.retry;
    if (step.correction) name += " · 纠正";
    if (step.decision) name += " · " + labels[step.decision];
    info.append(node("span", name));
    const details = [step.model];
    if (step.hits != null) details.push("召回 " + step.hits + " 条");
    if (step.selected != null) {
      details.push(`候选 ${step.items} 条 → 返回 ${step.selected} 条`, selectionLabels[step.selection]);
      if (step.evidence_tokens != null) details.push(`证据正文约 ${step.evidence_tokens} Token`);
    } else if (step.items != null) {
      if (step.name === "milvus.search") details.push(step.items + " 路查询");
      else if (step.name === "rag.rewrite") details.push("新增 " + step.items + " 条改写");
      else details.push(step.items + " 项");
    }
    if (step.input_tokens != null) details.push(`输入 ${step.input_tokens} / 输出 ${step.output_tokens}`);
    else if (step.tokens != null) details.push(step.tokens + " Token");
    if (step.cost_usd != null) details.push(money(step));
    info.append(node("small", details.filter(Boolean).join(" · ")));
    if (step.error) info.append(node("small", step.error, "trace-error"));
    const track = node("div", "", "trace-track");
    const bar = node("i", "", step.error ? "failed" : step.kind);
    const scale = 100 / Math.max(0.001, row.duration_ms);
    bar.style.left = Math.min(99, step.start_ms * scale) + "%";
    bar.style.width = Math.min(100, step.duration_ms * scale) + "%";
    track.append(bar);
    track.title = "开始于 " + duration(step.start_ms);
    line.append(info, track, node("span", duration(step.duration_ms)));
    body.append(line);
  }
}

async function openTraces(id = "") {
  const serial = ++generation;
  get("traces-back").hidden = !id;
  get("traces-refresh").hidden = Boolean(id);
  get("traces-title").textContent = id ? "执行详情" : "运行记录";
  body.textContent = "正在读取运行记录…";
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
  try {
    const data = await api(id ? "traces/" + encodeURIComponent(id) : "traces");
    if (serial !== generation) return;
    body.replaceChildren();
    if (id) renderTrace(data);
    else renderList(data);
  } catch (error) {
    if (serial === generation) body.textContent = error.message;
  }
}

get("traces-open").onclick = get("traces-back").onclick = get("traces-refresh").onclick = () => openTraces();
get("current-trace").onclick = event => openTraces(event.currentTarget.dataset.traceId);
get("traces-close").onclick = () => dialog.close();
