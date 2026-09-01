const chat = document.getElementById("chat");
const box = document.getElementById("box");
const send = document.getElementById("send");
const trace = document.getElementById("trace");
const apiInput = document.getElementById("api");

let history = [];
let botNode = null;

function add(role, text) {
  const d = document.createElement("div");
  d.className = "msg " + role;
  d.textContent = text;
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

function parseSSEChunk(buf, onEvent) {
  const parts = buf.split("\n\n");
  const rest = parts.pop() || "";
  for (const block of parts) {
    let event = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) continue;
    try {
      onEvent(event, JSON.parse(dataLines.join("\n")));
    } catch (e) {
      onEvent("error", { error: String(e) });
    }
  }
  return rest;
}

async function go() {
  const text = box.value.trim();
  if (!text) return;
  box.value = "";
  add("user", text);
  botNode = add("bot", "");
  send.disabled = true;
  const traces = [];
  try {
    const res = await fetch(apiInput.value.replace(/\/$/, "") + "/v1/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history }),
    });
    if (!res.ok || !res.body) throw new Error("HTTP " + res.status);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      buf = parseSSEChunk(buf, (event, data) => {
        if (event === "token" && data.text) botNode.textContent += data.text;
        if (event === "tool") {
          traces.push(data);
          add("tool", "调用 " + data.name);
        }
        if (event === "done") {
          history = data.history || history;
          if (data.reply) botNode.textContent = data.reply;
        }
        if (event === "error") add("tool", "错误: " + (data.error || "unknown"));
        chat.scrollTop = chat.scrollHeight;
      });
    }
    trace.textContent = traces.length ? JSON.stringify(traces, null, 2) : "本轮未调用工具";
  } catch (e) {
    add("tool", String(e));
  } finally {
    send.disabled = false;
    box.focus();
  }
}

send.onclick = go;
box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    go();
  }
});
