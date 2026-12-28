import { api } from "./api.js";

const get = id => document.getElementById(id);
const dialog = get("preferences-dialog");
const key = get("preference-key");
const value = get("preference-value");
const fields = get("preference-fields");
const note = get("preference-note");
const preferences = new Map();

function showPreference() {
  value.value = preferences.get(key.value) || "";
  get("forget").disabled = !preferences.has(key.value);
  note.textContent = "";
}

get("preferences-button").onclick = async () => {
  fields.disabled = true;
  preferences.clear();
  showPreference();
  dialog.showModal();
  note.textContent = "正在读取偏好…";
  try {
    const items = await api("preferences");
    for (const item of items) preferences.set(item.key, item.value);
    showPreference();
    fields.disabled = false;
  } catch (error) {
    note.textContent = error.message;
  }
};

get("preferences-close").onclick = () => dialog.close();
key.onchange = showPreference;
get("preferences-form").onsubmit = event => {
  event.preventDefault();
  if (!value.value.trim()) {
    note.textContent = "请输入偏好内容。";
    return;
  }
  updatePreference(false);
};
get("forget").onclick = () => {
  if (confirm("确定要忘记这条偏好吗？")) updatePreference(true);
};

async function updatePreference(remove) {
  fields.disabled = true;
  get("preferences-close").disabled = true;
  try {
    const path = "preferences/" + key.value;
    if (remove) {
      await api(path, { method: "DELETE" });
      preferences.delete(key.value);
    } else {
      const item = await api(path, { method: "PUT", body: { value: value.value.trim() } });
      preferences.set(item.key, item.value);
    }
    showPreference();
    note.textContent = remove ? "已忘记这条偏好。" : "已保存，将在下次提问时生效。";
  } catch (error) {
    note.textContent = error.message;
  } finally {
    fields.disabled = false;
    get("preferences-close").disabled = false;
  }
}

dialog.oncancel = event => {
  if (get("preferences-close").disabled) event.preventDefault();
};
