// 知识库界面独立于研究表单；导入复用服务端已有的 RAG 流程。
(() => {
  const get = (id) => document.getElementById(id);
  const dialog = get("knowledge-dialog");
  const filesInput = get("knowledge-files");
  let importing = false;
  let maxFileBytes = 2 * 1024 * 1024;
  let maxPdfBytes = 20 * 1024 * 1024;

  function node(tag, text, className = "") {
    const item = document.createElement(tag);
    item.textContent = text;
    item.className = className;
    return item;
  }

  function formatSize(size) {
    return size < 1024 ? `${size} B` : size < 1024 * 1024 ? `${(size / 1024).toFixed(1)} KiB` : `${(size / 1024 / 1024).toFixed(1)} MiB`;
  }

  function showError(message) {
    get("knowledge-error").textContent = message;
    get("knowledge-error").hidden = !message;
  }

  async function readResponse(response) {
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = data?.detail;
      throw new Error((typeof detail === "string" ? detail : detail?.message) || `操作失败（HTTP ${response.status}），请确认后端已启动并重试。`);
    }
    if (!data) throw new Error("服务返回了无效结果，请刷新列表确认。");
    return data;
  }

  function renderFiles(documents) {
    const list = get("knowledge-list");
    list.replaceChildren();
    get("knowledge-count").textContent = `${documents.length} 个文件`;
    const labels = { indexed: "已导入", failed: "导入失败", untracked: "未登记", changed: "内容已变更", stale: "需重新导入", pending: "导入中" };
    for (const file of documents) {
      const row = node("div", "", "knowledge-file");
      const info = node("div", "", "knowledge-file-info");
      info.append(node("strong", file.name));
      if (file.paper) {
        const source = node("a", file.paper.title);
        source.href = file.paper.page_url;
        source.target = "_blank";
        source.rel = "noopener noreferrer";
        info.append(source);
      }
      const metadata = [formatSize(file.size_bytes)];
      if (Number.isInteger(file.chunk_count)) metadata.push(`${file.chunk_count} 个文本块`);
      if (file.imported_at) {
        const date = new Date(file.imported_at);
        if (!Number.isNaN(date.getTime())) metadata.push(date.toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }));
      }
      info.append(node("p", metadata.join(" · ")));
      if (file.error) info.append(node("p", file.error, "knowledge-file-error"));
      const badge = node("span", labels[file.status] || "需确认", "status-badge");
      if (file.status === "indexed") badge.classList.add("complete");
      else if (file.status !== "untracked") badge.classList.add("partial");
      row.append(info, badge);
      list.append(row);
    }
    if (!documents.length) list.append(node("p", "还没有本地资料，选择文件开始导入。", "knowledge-empty"));
  }

  async function refreshFiles() {
    get("knowledge-refresh").disabled = true;
    get("knowledge-list").setAttribute("aria-busy", "true");
    try {
      const data = await readResponse(await fetch("/api/knowledge/documents"));
      if (!Array.isArray(data.documents)) throw new Error("文件列表格式不正确，请重试。");
      if (Number.isInteger(data.max_file_bytes) && data.max_file_bytes > 0) maxFileBytes = data.max_file_bytes;
      if (Number.isInteger(data.max_pdf_bytes) && data.max_pdf_bytes > 0) maxPdfBytes = data.max_pdf_bytes;
      get("upload-hint").textContent = `支持文字版论文 PDF（最多 ${formatSize(maxPdfBytes)}），以及 UTF-8 编码的 TXT / Markdown（最多 ${formatSize(maxFileBytes)}）。`;
      renderFiles(data.documents);
    } catch (error) {
      showError(error instanceof TypeError ? "无法连接知识库服务，请确认后端已启动。" : error.message);
    } finally {
      get("knowledge-list").removeAttribute("aria-busy");
      get("knowledge-refresh").disabled = importing;
    }
  }

  function showSelection() {
    const list = get("selected-files");
    list.replaceChildren();
    for (const file of filesInput.files) list.append(node("li", `${file.name} · ${formatSize(file.size)}`));
    list.hidden = !filesInput.files.length;
    get("import-button").disabled = importing || !filesInput.files.length;
  }

  function setImporting(value, label = "正在导入…") {
    importing = value;
    filesInput.disabled = value;
    get("import-button").disabled = value || !filesInput.files.length;
    get("import-button").textContent = value ? label : "导入知识库";
    get("paper-query").disabled = value;
    get("paper-search-button").disabled = value;
    get("paper-results").querySelectorAll("button").forEach((button) => { button.disabled = value; });
    get("knowledge-close").disabled = value;
    get("knowledge-refresh").disabled = value;
    dialog.setAttribute("aria-busy", String(value));
  }

  get("knowledge-button").addEventListener("click", () => {
    dialog.showModal();
    showError("");
    get("knowledge-list").textContent = "正在读取文件列表…";
    refreshFiles();
  });
  get("knowledge-close").addEventListener("click", () => { if (!importing) dialog.close(); });
  dialog.addEventListener("cancel", (event) => { if (importing) event.preventDefault(); });
  get("knowledge-refresh").addEventListener("click", () => { showError(""); refreshFiles(); });
  filesInput.addEventListener("change", () => { showError(""); showSelection(); });

  get("knowledge-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (importing) return;
    const files = Array.from(filesInput.files);
    if (!files.length) return;
    showError("");
    for (const file of files) {
      if (!/\.(txt|md|pdf)$/i.test(file.name)) return showError(`“${file.name}”不是 TXT、Markdown 或 PDF 文件。`);
      if (!file.size) return showError(`“${file.name}”是空文件。`);
      const limit = /\.pdf$/i.test(file.name) ? maxPdfBytes : maxFileBytes;
      if (file.size > limit) return showError(`“${file.name}”超过 ${formatSize(limit)} 的大小限制。`);
    }
    setImporting(true);
    get("import-results").replaceChildren();
    get("import-results").hidden = false;
    get("import-progress").hidden = false;
    let succeeded = 0;
    try {
      for (const [index, file] of files.entries()) {
        const startedAt = performance.now();
        const updateProgress = () => {
          const seconds = Math.floor((performance.now() - startedAt) / 1000);
          const hint = /\.pdf$/i.test(file.name) ? "PDF 解析和入库可能需要较长时间。" : "";
          get("import-progress").textContent = `正在导入 ${index + 1} / ${files.length}：${file.name}。${hint}已等待 ${seconds} 秒，请保持页面打开。`;
        };
        updateProgress();
        const progressTimer = window.setInterval(updateProgress, 1000);
        try {
          const response = await fetch(`/api/knowledge/import?filename=${encodeURIComponent(file.name)}`, {
            method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
          });
          const data = await readResponse(response);
          if (data.document?.status !== "indexed" || !Number.isInteger(data.document.chunk_count)) throw new Error("未收到完整导入结果，请刷新列表确认。");
          const outcome = data.duplicate ? "已导入过，跳过重复处理" : `导入完成，${data.document.chunk_count} 个文本块`;
          get("import-results").append(node("li", `${file.name}：${outcome}`, "import-success"));
          succeeded += 1;
        } catch (error) {
          const message = error instanceof TypeError ? "连接中断，请刷新列表确认后重试。" : error.message;
          get("import-results").append(node("li", `${file.name}：${message}`, "import-failure"));
        } finally {
          window.clearInterval(progressTimer);
        }
      }
      get("import-progress").textContent = `本次处理完成：成功 ${succeeded} 个，失败 ${files.length - succeeded} 个。`;
      if (succeeded === files.length) { filesInput.value = ""; showSelection(); }
      await refreshFiles();
    } finally {
      setImporting(false);
    }
  });

  // 搜索只读取论文元数据；用户选择后才下载全文并调用已有 RAG 入库。
  get("paper-search-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (importing) return;
    const query = get("paper-query").value.trim();
    if (!query) return;
    showError("");
    setImporting(true, "导入知识库");
    get("paper-search-button").textContent = "搜索中…";
    get("paper-results").textContent = "正在查询 arXiv，请稍候…";
    try {
      const data = await readResponse(await fetch(`/api/knowledge/papers/search?query=${encodeURIComponent(query)}`));
      if (!Array.isArray(data.papers)) throw new Error("论文列表格式不正确，请重试。");
      const list = get("paper-results");
      list.replaceChildren();
      for (const paper of data.papers) {
        const card = node("article", "", "paper-card");
        const title = node("a", paper.title, "paper-title");
        title.href = paper.page_url; title.target = "_blank"; title.rel = "noopener noreferrer";
        card.append(title, node("p", `${paper.paper_id} · ${paper.published.slice(0, 10)} · ${paper.authors.slice(0, 4).join(", ")}`, "section-description"));
        const details = node("details", "");
        details.append(node("summary", "查看摘要"), node("p", paper.summary));
        const button = node("button", "下载并导入知识库", "text-button");
        button.type = "button";
        button.addEventListener("click", () => importPaper(paper, button));
        card.append(details, button); list.append(card);
      }
      if (!data.papers.length) list.append(node("p", "未找到论文，请缩短检索词或换用英文主题词。"));
    } catch (error) {
      get("paper-results").replaceChildren();
      showError(error instanceof TypeError ? "无法连接服务，请检查网络后重试。" : error.message);
    } finally {
      get("paper-search-button").textContent = "搜索论文";
      setImporting(false);
    }
  });

  async function importPaper(paper, button) {
    if (importing) return;
    showError("");
    setImporting(true, "导入知识库");
    button.textContent = "正在下载并入库…";
    get("import-progress").hidden = false;
    const started = Date.now();
    const progress = () => {
      get("import-progress").textContent = `正在下载、解析并入库 ${paper.paper_id}，已等待 ${Math.floor((Date.now() - started) / 1000)} 秒。请保持页面打开。`;
    };
    progress();
    const timer = setInterval(progress, 1000);
    try {
      const data = await readResponse(await fetch("/api/knowledge/papers/import", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ paper_id: paper.paper_id }),
      }));
      if (data.document?.status !== "indexed") throw new Error("未收到完整导入结果，请刷新列表确认。");
      get("import-progress").textContent = data.duplicate ? "该版本论文已入库，已跳过重复处理。" : `导入完成：${data.document.chunk_count} 个文本块。`;
      button.textContent = "已入库 · 可再次检查";
    } catch (error) {
      get("import-progress").textContent = "本次论文导入未完成，可以重试。";
      button.textContent = "重试导入";
      showError(error instanceof TypeError ? "连接中断，请刷新列表确认后重试。" : error.message);
    } finally {
      clearInterval(timer);
      await refreshFiles();
      setImporting(false);
    }
  }
})();
