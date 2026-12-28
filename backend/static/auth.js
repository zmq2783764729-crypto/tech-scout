import { api, hasSession, startSession } from "./api.js";

const get = id => document.getElementById(id);
const password = get("password");
let registering = false;

function showError(message) {
  get("auth-error").textContent = message;
  get("auth-error").hidden = !message;
}

function reveal(visible) {
  password.type = visible ? "text" : "password";
  get("show-password").setAttribute("aria-pressed", String(visible));
  get("slash").setAttribute("visibility", visible ? "visible" : "hidden");
}

function setMode(register) {
  registering = register;
  document.title = register ? "注册 · TechScout" : "登录 · TechScout";
  get("auth-title").textContent = register ? "创建账号" : "欢迎回来";
  get("auth-intro").textContent = register ? "注册后即可建立你的私人知识库。" : "登录后继续你的研究。";
  get("submit-btn").textContent = register ? "注册并登录" : "登录";
  get("switch-hint").textContent = register ? "已有账号？" : "还没有账号？";
  get("switch-btn").textContent = register ? "返回登录" : "立即注册";
  password.autocomplete = register ? "new-password" : "current-password";
  reveal(false);
  showError("");
}

get("show-password").onclick = () => reveal(password.type === "password");
get("switch-btn").onclick = () => {
  setMode(!registering);
  password.value = "";
  get("username").focus();
};

get("auth-form").onsubmit = async event => {
  event.preventDefault();
  const body = { username: get("username").value.trim(), password: password.value };
  if (body.username.length < 3) return showError("用户名至少需要 3 个字符。");
  showError("");
  get("fields").disabled = true;
  get("submit-btn").textContent = registering ? "正在注册…" : "正在登录…";
  const options = { method: "POST", body, anonymous: true };
  let created = false;
  try {
    if (registering) {
      await api("auth/register", options);
      created = true;
      setMode(false);
    }
    const result = await api("auth/login", options);
    startSession(result.access_token);
  } catch (error) {
    showError((created ? "账号已创建，请重新登录。" : "") + error.message);
    get("submit-btn").textContent = registering ? "注册并登录" : "登录";
    get("fields").disabled = false;
  }
};

if (hasSession()) {
  location.replace("/");
} else {
  get("fields").disabled = false;
  if (new URLSearchParams(location.search).has("expired")) showError("登录已过期，请重新登录。");
}
