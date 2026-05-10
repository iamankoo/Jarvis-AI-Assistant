const transcript = document.getElementById("transcript");
const eventStream = document.getElementById("eventStream");
const memoryTimeline = document.getElementById("memoryTimeline");
const stateCards = document.getElementById("stateCards");
const voiceStateCards = document.getElementById("voiceStateCards");
const providerChip = document.getElementById("providerChip");
const envChip = document.getElementById("envChip");
const voiceChip = document.getElementById("voiceChip");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const executeToggle = document.getElementById("executeToggle");
const wakeButton = document.getElementById("wakeButton");
const refreshButton = document.getElementById("refreshButton");
const voiceStartButton = document.getElementById("voiceStartButton");
const voiceStopButton = document.getElementById("voiceStopButton");
const voiceInterruptButton = document.getElementById("voiceInterruptButton");

function addMessage(role, text, meta = "") {
  const card = document.createElement("article");
  card.className = `message ${role}`;
  card.innerHTML = `<small>${role}${meta ? ` - ${meta}` : ""}</small><div>${escapeHtml(text).replace(/\n/g, "<br />")}</div>`;
  transcript.prepend(card);
}

function addEvent(event) {
  const card = document.createElement("article");
  card.className = "event-card";
  card.innerHTML = `<small>${event.type}</small><div>${escapeHtml(JSON.stringify(event.payload, null, 2))}</div>`;
  eventStream.prepend(card);
}

function renderMemory(payload) {
  memoryTimeline.innerHTML = "";
  payload.memories
    .slice()
    .reverse()
    .forEach((memory) => {
      const card = document.createElement("article");
      card.className = "memory-card";
      card.innerHTML = `<small>${memory.category} - importance ${memory.importance}</small><div>${escapeHtml(memory.content)}</div>`;
      memoryTimeline.append(card);
    });
}

function renderState(payload) {
  providerChip.textContent = `provider: ${payload.settings.default_provider}`;
  envChip.textContent = payload.settings.environment;
  stateCards.innerHTML = "";

  const cards = [
    {
      title: "Wake Words",
      body: payload.settings.wake_words.join(", "),
    },
    {
      title: "Preferred Style",
      body: payload.profile.preferred_style || "english",
    },
    {
      title: "Providers",
      body: payload.capabilities.models.join(", "),
    },
    {
      title: "Plugins",
      body: payload.plugins.map((plugin) => plugin.name).join(", ") || "No plugins discovered",
    },
  ];

  cards.forEach((item) => {
    const card = document.createElement("article");
    card.className = "state-card";
    card.innerHTML = `<strong>${item.title}</strong><span class="muted">${escapeHtml(item.body)}</span>`;
    stateCards.append(card);
  });

  if (payload.voice) {
    renderVoiceState(payload.voice);
  }
}

function renderVoiceState(payload) {
  voiceChip.textContent = payload.state || "idle";
  voiceChip.className = `chip status-${payload.state || "idle"}`;
  voiceStateCards.innerHTML = "";

  const cards = [
    {
      title: "Loop",
      body: payload.active ? "background listening active" : "idle",
    },
    {
      title: "Last Transcript",
      body: payload.last_transcript || "No speech captured yet",
    },
    {
      title: "Transcriber",
      body: `${payload.transcriber.backend} / ${payload.transcriber.model_name}`,
    },
    {
      title: "Speaker",
      body: payload.speaker.available ? "ready" : payload.speaker.last_error || "unavailable",
    },
    {
      title: "Listener",
      body: payload.listener.available
        ? `${payload.listener.sample_rate} Hz, ${payload.listener.activity_backend}`
        : payload.listener.last_error || "unavailable",
    },
  ];

  cards.forEach((item) => {
    const card = document.createElement("article");
    card.className = "state-card";
    card.innerHTML = `<strong>${item.title}</strong><span class="muted">${escapeHtml(item.body)}</span>`;
    voiceStateCards.append(card);
  });
}

async function loadState() {
  const [state, memory] = await Promise.all([
    fetchJson("/api/state"),
    fetchJson("/api/memory"),
  ]);
  renderState(state);
  renderMemory(memory);
}

async function sendChat(text, execute = false) {
  addMessage("user", text);
  const response = await fetchJson("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: "boss",
      text,
      execute,
      mood: "neutral",
    }),
  });
  addMessage("assistant", response.text, response.provider);
  providerChip.textContent = `provider: ${response.provider}`;
  await loadState();
}

async function wakeJarvis() {
  const response = await fetchJson("/api/wake", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mood: "neutral", session_id: "boss" }),
  });
  addMessage("assistant", response.text, "wakeword");
}

async function startVoice() {
  const state = await fetchJson("/api/voice/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mood: "neutral", session_id: "boss" }),
  });
  renderVoiceState(state);
}

async function stopVoice() {
  const state = await fetchJson("/api/voice/stop", {
    method: "POST",
  });
  renderVoiceState(state);
}

async function interruptVoice() {
  const state = await fetchJson("/api/voice/interrupt", {
    method: "POST",
  });
  renderVoiceState(state);
}

function connectEvents() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${protocol}://${location.host}/ws/events`);
  socket.addEventListener("message", (event) => {
    const payload = JSON.parse(event.data);
    addEvent(payload);
    if (payload.type === "response.created") {
      addMessage("assistant", payload.payload.text, payload.payload.provider);
    }
    if (payload.type.startsWith("voice.") || payload.type.startsWith("speech.")) {
      renderVoiceState(payload.payload);
    }
  });
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status}`);
  }
  return response.json();
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = chatInput.value.trim();
  if (!text) {
    return;
  }
  chatInput.value = "";
  await sendChat(text, executeToggle.checked);
});

wakeButton.addEventListener("click", async () => {
  await wakeJarvis();
});

refreshButton.addEventListener("click", async () => {
  await loadState();
});

voiceStartButton.addEventListener("click", async () => {
  await startVoice();
});

voiceStopButton.addEventListener("click", async () => {
  await stopVoice();
});

voiceInterruptButton.addEventListener("click", async () => {
  await interruptVoice();
});

connectEvents();
loadState();
