// 仅向本站的 API 发送登录凭证，文件上传保留原始二进制内容。
const tokenKey = "techscout.token";
const loginPage = "/static/login.html";

export function hasSession() {
  return Boolean(sessionStorage.getItem(tokenKey));
}

export function startSession(token) {
  if (!token) throw new Error("登录响应缺少凭证，请重试。");
  sessionStorage.removeItem("techscout.chat");
  sessionStorage.setItem(tokenKey, token);
  location.replace("/");
}

export function logout(expired = false) {
  sessionStorage.removeItem(tokenKey);
  sessionStorage.removeItem("techscout.chat");
  location.replace(loginPage + (expired ? "?expired=1" : ""));
}

export async function api(path, { method = "GET", body, anonymous = false } = {}) {
  const headers = {};
  const token = sessionStorage.getItem(tokenKey);
  if (!anonymous) {
    if (!token) {
      logout();
      throw new Error("请先登录。");
    }
    headers.Authorization = "Bearer " + token;
  }
  if (body instanceof Blob) {
    headers["Content-Type"] = "application/octet-stream";
  } else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(body);
  }

  let response;
  try {
    response = await fetch("/api/" + path, { method, headers, body, cache: "no-store" });
  } catch {
    throw new Error("无法连接服务，请检查网络或稍后重试。");
  }
  if (!anonymous && response.status === 401) {
    if (token === sessionStorage.getItem(tokenKey)) logout(true);
    throw new Error("登录已过期，请重新登录。");
  }
  if (response.status === 204) return;
  const data = await response.json().catch(() => null);
  const traceId = response.headers.get("X-Trace-Id");
  if (!response.ok) {
    const detail = data?.detail;
    const message = typeof detail === "string" ? detail : detail?.message;
    if (response.status === 422) throw new Error(message || "请检查输入格式和长度。");
    const hint = traceId ? " 运行编号 " + traceId.slice(0, 8) : "";
    throw new Error((message || `请求失败（HTTP ${response.status}），请稍后重试。`) + hint);
  }
  if (data == null) throw new Error("服务未返回有效数据，请重试。");
  if (traceId && !Array.isArray(data)) data.trace_id = traceId;
  return data;
}
