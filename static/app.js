const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const chatBox = document.getElementById("chatBox");
const graphWrap = document.getElementById("graph");
const intentText = document.getElementById("intentText");
const functionsList = document.getElementById("functionsList");
const traceList = document.getElementById("traceList");
const sendButton = chatForm.querySelector("button");

const graphNodes = [
  "intent_classification",
  "agent_response",
];

const stageLabels = {
  intent_classification: "Phân loại ý định",
  agent_response: "Phản hồi tác vụ",
};

let sessionId = crypto.randomUUID();
let ws = null;

function setupGraphUI() {
  graphWrap.innerHTML = "";
  graphNodes.forEach((name) => {
    const el = document.createElement("div");
    el.className = "node";
    el.id = `node-${name}`;
    el.innerHTML = `<strong>${stageLabels[name] || name}</strong>`;
    graphWrap.appendChild(el);
  });
}

function connectWs() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${protocol}://${location.host}/ws/${sessionId}`);

  ws.onmessage = (event) => {
    const payload = JSON.parse(event.data);

    if (payload.type === "trace") {
      handleTrace(payload);
      return;
    }

    if (payload.type === "trace_stage") {
      handleStageTrace(payload);
      return;
    }

    if (payload.type === "chat_done") {
      addMessage("bot", payload.answer);
      renderFunctions(payload.functions || []);
    }
  };
}

function addMessage(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
}

function renderFunctions(names) {
  functionsList.innerHTML = "";
  [...new Set(names)].forEach((name) => {
    const li = document.createElement("li");
    li.textContent = name;
    functionsList.appendChild(li);
  });
}

function handleTrace(payload) {
  if (payload.intent) {
    intentText.textContent = `Intent: ${payload.intent}`;
  }

  renderFunctions(payload.functions || []);

  const li = document.createElement("li");
  li.textContent = `node:${payload.node}${payload.preview ? ` | ${payload.preview}` : ""}`;
  traceList.prepend(li);
}

function handleStageTrace(payload) {
  const nodeEl = document.getElementById(`node-${payload.stage}`);
  if (!nodeEl) return;

  if (payload.status === "running") {
    nodeEl.classList.add("running");
    nodeEl.classList.remove("done");
  }

  if (payload.status === "done") {
    nodeEl.classList.remove("running");
    nodeEl.classList.add("done");
  }

  if (payload.intent) {
    intentText.textContent = `Intent: ${payload.intent}`;
  }

  const li = document.createElement("li");
  li.textContent = `stage:${payload.stage} | ${payload.status}`;
  traceList.prepend(li);
}

async function sendChat(message) {
  addMessage("user", message);
  sendButton.disabled = true;
  sendButton.textContent = "Sending...";

  const running = document.querySelectorAll(".node");
  running.forEach((n) => n.classList.remove("running", "done"));

  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId }),
  });

  if (!res.ok) {
    addMessage("bot", "Server đang gặp lỗi, thử lại sau.");
  }

  sendButton.disabled = false;
  sendButton.textContent = "Gửi";
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = chatInput.value.trim();
  if (!text) return;
  chatInput.value = "";
  await sendChat(text);
});

chatInput.addEventListener("keydown", async (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    const text = chatInput.value.trim();
    if (!text) return;
    chatInput.value = "";
    await sendChat(text);
  }
});

setupGraphUI();
connectWs();
addMessage("bot", "Xin chào! Hãy mô tả chuyến đi bạn muốn lên kế hoạch.");
