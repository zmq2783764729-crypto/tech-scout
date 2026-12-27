const byId = (id) => document.getElementById(id);
const form = byId("research-form");
const question = byId("question");
let currentReport = null;
let busy = false;
let historyReady = false;
const chats = byId("chat-list");
const turns = byId("turn-list");
const historyNote = byId("history-note");
let savedTurns = [];
let timer;
let noticeTimer;

function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function notify(message) {
  clearTimeout(noticeTimer);
  byId("notice").textContent = message;
  byId("notice").hidden = false;
  noticeTimer = setTimeout(() => { byId("notice").hidden = true; }, 3000);
}

function setStatus(text, className = "") {
  byId("report-status").textContent = text;
  byId("report-status").className = `status-badge ${className}`;
}

function setBusy(value) {
  busy = value;
  byId("history-fields").disabled = value || !historyReady;
  byId("form-fields").disabled = value;
  byId("knowledge-button").disabled = value;
  byId("button-spinner").hidden = !value;
  byId("submit-label").textContent = value ? "正在研究…" : "开始研究";
  byId("loading-state").hidden = !value;
  byId("empty-state").hidden = value || Boolean(currentReport);
  byId("report-content").hidden = value || !currentReport;
  byId("report-panel").setAttribute("aria-busy", String(value));
  byId("copy-button").disabled = value || !currentReport;
  byId("download-button").disabled = value || !currentReport;
  clearInterval(timer);
  if (value) {
    setStatus("研究中", "running");
    const started = Date.now();
    byId("elapsed-time").textContent = "已等待 0 秒";
    timer = setInterval(() => {
      byId("elapsed-time").textContent = `已等待 ${Math.floor((Date.now() - started) / 1000)} 秒`;
    }, 1000);
  } else if (currentReport) {
    const partial = currentReport.status === "insufficient_evidence";
    const clarify = currentReport.status === "needs_clarification";
    setStatus(clarify ? "需要补充信息" : partial ? "资料有缺口" : currentReport.route === "direct" ? "回答完成" : "研究完成", partial || clarify ? "partial" : "complete");
  } else {
    setStatus("等待开始");
  }
}

// 通过 DOM 节点呈现 Markdown 的常用格式，原文中的 HTML 始终作为文字显示。
function appendInline(parent, text) {
  const pattern = /\*\*([^*]+)\*\*|`([^`]+)`|\[(E-[^\]\s]+)\]/g;
  let offset = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(document.createTextNode(text.slice(offset, match.index)));
    if (match[1]) parent.append(element("strong", match[1]));
    else if (match[2]) parent.append(element("code", match[2]));
    else {
      const target = byId(`source-${match[3]}`);
      const citation = element(target ? "a" : "span", match[0], "citation");
      if (target) {
        citation.href = `#${encodeURIComponent(target.id)}`;
        citation.title = "查看引用原文";
        citation.addEventListener("click", (event) => {
          event.preventDefault();
          target.open = true;
          target.scrollIntoView({ block: "center" });
          target.querySelector("summary").focus({ preventScroll: true });
        });
      }
      parent.append(citation);
    }
    offset = match.index + match[0].length;
  }
  parent.append(document.createTextNode(text.slice(offset)));
}

function renderMarkdown(markdown) {
  const root = byId("report-body");
  root.replaceChildren();
  let list = null;
  let code = null;
  for (const line of markdown.split(/\r?\n/)) {
    if (/^\s*```/.test(line)) {
      list = null;
      if (code) code = null;
      else { const pre = element("pre", ""); code = element("code", ""); pre.append(code); root.append(pre); }
      continue;
    }
    if (code) { code.append(document.createTextNode(`${line}\n`)); continue; }
    if (!line.trim()) { list = null; continue; }
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    const bullet = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)$/);
    const quote = line.match(/^>\s?(.*)$/);
    if (bullet) {
      const tag = /^\s*\d+\./.test(line) ? "ol" : "ul";
      if (!list || list.localName !== tag) { list = element(tag, ""); root.append(list); }
      const item = element("li", ""); appendInline(item, bullet[1]); list.append(item);
    } else {
      list = null;
      const node = element(heading ? `h${Math.min(heading[1].length + 1, 6)}` : quote ? "blockquote" : "p", "");
      appendInline(node, heading ? heading[2] : quote ? quote[1] : line);
      root.append(node);
    }
  }
}

function renderReport(report) {
  byId("report-question").textContent = `问题：${report.question}`;
  byId("report-title").textContent = report.route === "direct" ? "通用回答" : "研究报告";
  byId("evidence-section").hidden = ["direct", "clarify"].includes(report.route);
  const routes = { direct: "通用回答", rag: "快速 RAG", research: "深入研究", clarify: "澄清问题" };
  byId("report-route").textContent = `${routes[report.route] || "深入研究"}${report.route_reason ? `：${report.route_reason}` : ""}`;
  byId("warnings-section").hidden = !report.warnings?.length;
  byId("warnings-list").replaceChildren(...(report.warnings || []).map((text) => element("li", text)));
  const calls = report.tool_calls || [];
  byId("tool-trace").hidden = !calls.length;
  byId("tool-trace-list").replaceChildren(...calls.map((call) => element("li", `${call.role} → ${call.name}：${call.success ? "成功" : "失败"}`)));
  const evidence = report.evidence || [];
  byId("evidence-count").textContent = `${evidence.length} 条`;
  byId("evidence-list").replaceChildren();
  for (const item of evidence) {
    const details = element("details", "", "evidence-item");
    details.id = `source-${item.evidence_id}`;
    details.append(element("summary", `${item.source} · ${item.locator}`));
    details.append(element("p", item.evidence_id, "evidence-meta"));
    details.append(element("div", item.text, "evidence-text"));
    byId("evidence-list").append(details);
  }
  if (!evidence.length) byId("evidence-list").append(element("p", "本次没有可引用的资料。", "no-evidence"));
  const limitations = report.limitations || [];
  byId("limitations-section").hidden = !limitations.length;
  byId("limitations-list").replaceChildren(...limitations.map((text) => element("li", text)));
  renderMarkdown(report.markdown);
  currentReport = report;
}

function isValidReport(data) {
  return data && typeof data.question === "string"
    && typeof data.markdown === "string" && data.markdown.trim().length > 0
    && ["completed", "insufficient_evidence", "needs_clarification"].includes(data.status)
    && Array.isArray(data.evidence) && data.evidence.every((item) => item
      && ["evidence_id", "source", "locator", "text"].every((key) => typeof item[key] === "string"))
    && Array.isArray(data.limitations) && data.limitations.every((item) => typeof item === "string");
}

question.addEventListener("input", () => {
  question.setCustomValidity("");
  byId("question-count").textContent = `${Array.from(question.value).length} / 2000`;
});
document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    if (busy) return;
    question.value = button.dataset.example;
    question.dispatchEvent(new Event("input"));
    question.focus();
  });
});

async function loadHistory(id, refreshList = false) {
  byId("history-fields").disabled = true;
  byId("form-fields").disabled = true;
  try {
    if (refreshList) {
      const response = await fetch("/api/conversations");
      if (!response.ok) throw new Error();
      const items = await response.json();
      chats.replaceChildren(new Option("新会话", ""), ...items.map(c => new Option(c.title, c.id)));
    }
    chats.value = id;
    savedTurns = [];
    if (chats.value) {
      const response = await fetch("/api/conversations/" + chats.value);
      if (!response.ok) throw new Error();
      savedTurns = await response.json();
    } else {
      chats.value = "";
    }
    turns.replaceChildren(...savedTurns.map((t, i) => new Option(`${i + 1}. ${t.question}`, i)));
    turns.hidden = !savedTurns.length;
    turns.selectedIndex = savedTurns.length - 1;
    if (savedTurns.length) renderReport(savedTurns.at(-1).report);
    else {
      currentReport = null;
      byId("report-title").textContent = "研究报告";
    }
    sessionStorage.setItem("techscout.chat", chats.value);
    historyReady = true;
    historyNote.textContent = "问答保存在本机，按浏览器区分。提问时请写明研究对象，暂不自动关联上文。";
  } catch {
    historyReady = false;
    historyNote.textContent = "历史记录暂不可用。当前仍可提问，新回答请自行下载。";
  } finally {
    setBusy(false);
  }
}

byId("new-chat").addEventListener("click", () => {
  loadHistory("");
  question.value = "";
  question.dispatchEvent(new Event("input"));
  question.focus();
});
chats.addEventListener("change", () => loadHistory(chats.value));
turns.addEventListener("change", () => {
  renderReport(savedTurns[turns.selectedIndex].report);
  setBusy(false);
});
loadHistory(sessionStorage.getItem("techscout.chat") || "", true);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  const text = question.value.trim();
  if (!text) {
    question.setCustomValidity("请输入问题。");
    question.reportValidity();
    return;
  }
  byId("form-error").hidden = true;
  setBusy(true);
  try {
    const query = chats.value ? "?conversation_id=" + encodeURIComponent(chats.value) : "";
    const response = await fetch(historyReady ? "/api/conversations/turns" + query : "/api/research", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text, mode: byId("research-mode").value, use_web: byId("use-web").checked, max_subtasks: Number(byId("max-subtasks").value), max_review_rounds: Number(byId("max-rounds").value) }),
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = data?.detail;
      const message = typeof detail === "string" ? detail : detail?.message || (Array.isArray(detail) ? detail[0]?.msg : null);
      throw new Error(message || `研究暂时无法完成（HTTP ${response.status}），请稍后重试。`);
    }
    if (!isValidReport(data)) {
      throw new Error("收到的报告格式不完整，请重试。");
    }
    renderReport(data);
    const id = response.headers.get("X-Conversation-Id");
    if (id) {
      if (!chats.value) chats.add(new Option(text.slice(0, 80), id), 1);
      chats.value = id;
      savedTurns.push({ question: text, report: data });
      turns.add(new Option(`${savedTurns.length}. ${text}`, savedTurns.length - 1));
      turns.hidden = false;
      turns.selectedIndex = savedTurns.length - 1;
      sessionStorage.setItem("techscout.chat", id);
    }
    if (window.innerWidth <= 740) byId("report-panel").scrollIntoView({ block: "start" });
  } catch (error) {
    byId("form-error").textContent = error instanceof TypeError ? "无法连接服务，请确认后端正在运行。" : error.message;
    byId("form-error").hidden = false;
  } finally {
    setBusy(false);
  }
});

byId("copy-button").addEventListener("click", async () => {
  if (!currentReport || busy) return;
  try { await navigator.clipboard.writeText(currentReport.markdown); notify("报告已复制"); }
  catch { notify("复制失败，可以下载 Markdown 文件保存。"); }
});
byId("download-button").addEventListener("click", () => {
  if (!currentReport || busy) return;
  const url = URL.createObjectURL(new Blob([currentReport.markdown], { type: "text/markdown;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `techscout-${new Date().toISOString().replace(/[:.]/g, "-")}.md`;
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function checkService() {
  try {
    const response = await fetch("/health");
    const data = await response.json();
    if (!response.ok || data.status !== "ok") throw new Error();
    byId("service-status").textContent = "服务可用";
    byId("service-status").className = "service-status online";
  } catch {
    byId("service-status").textContent = "服务未连接";
    byId("service-status").className = "service-status offline";
  }
}
checkService();
