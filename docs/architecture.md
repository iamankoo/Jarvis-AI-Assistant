# Jarvis OS Architecture

## Design goals

- Low-latency request handling
- Voice-first and multimodal readiness
- Local-first memory and privacy controls
- Provider-agnostic AI routing
- Multi-agent internal planning
- Production maintainability through modular boundaries

## Runtime flow

```mermaid
flowchart LR
    MIC["Microphone"] --> LISTENER["Listener Engine"]
    LISTENER --> STT["Whisper Transcriber"]
    STT --> WAKE["Wake-Word Engine"]
    WAKE --> ORCH["Assistant Orchestrator"]
    ORCH --> MEMORY["Memory Manager"]
    ORCH --> AGENTS["Agent Registry"]
    ORCH --> AUTO["Automation Engine"]
    ORCH --> ROUTER["Model Router"]
    ROUTER --> PROVIDERS["Gemini / Groq / OpenAI / Claude / Ollama / Mock"]
    ORCH --> TTS["Speaker Engine"]
    TTS --> OUT["Speaker Output"]
    ORCH --> EVENTS["Event Bus"]
    EVENTS --> UI["Dashboard UI"]
```

## Core modules

### `core`

- Shared domain models
- Event bus
- Central orchestration logic

### `speech`

- Language style detection
- Wake-word routing
- Passive microphone capture
- Energy-based or WebRTC VAD speech segmentation
- Faster-whisper first STT
- SpeechRecognition fallback STT
- Queued pyttsx3 TTS
- Background conversation loop with websocket events

### `memory`

- Persistent long-term memory
- Semantic retrieval
- User preference and habit tracking
- Voice interaction profile updates
- Memory edit and delete support
- Knowledge graph style tag relationships

### `ai`

- Provider abstraction layer
- Dynamic fallback routing
- Local-only mode support
- Fast-path mock provider for development

### `agents`

- Internal specialist routing
- Planner-first execution model
- Hooks for coding, research, scheduling, memory, automation, and vision agents

### `automation`

- Intent parsing
- Safe desktop action planning
- Execution toggles for automation
- Future browser, filesystem, and application control

### `vision`

- OCR/screen-aware integration points
- Webcam and gesture extension surface

### `api`

- REST control plane
- Voice control endpoints
- Websocket event stream
- UI hosting
- Memory CRUD surface

### `plugins`

- Manifest-based plugin discovery
- Capability registration surface

## Voice session flow

1. Listener waits in passive mode for speech.
2. STT transcribes the captured phrase.
3. Wake-word engine checks for `hello jarvis`, `hey jarvis`, or `jarvis`.
4. If wake-only, Jarvis responds with a dynamic greeting.
5. Listener captures the actual command turn.
6. Orchestrator routes the request through memory, agents, automation, and providers.
7. TTS speaks the final response.
8. Event bus publishes `voice.*` and `speech.*` events to the dashboard.

## Current implementation notes

- Wake-word detection is transcript-based today, not raw-audio keyword spotting.
- `faster-whisper` is the preferred STT backend, with lazy model loading.
- If whisper fails to initialize, the system can fall back to `SpeechRecognition`.
- The listener automatically falls back to energy-based activity detection when `webrtcvad` is unavailable.
- TTS is currently offline-first through `pyttsx3`.

## Production evolution path

1. Add low-CPU audio wake-word engines such as Porcupine or openWakeWord.
2. Replace half-duplex speech with true streaming STT/TTS and barge-in support.
3. Add higher quality TTS adapters such as Edge TTS, Piper, XTTS, or ElevenLabs.
4. Replace JSON memory with a layered storage stack:
   - Postgres for metadata
   - Qdrant or Chroma for vector recall
   - encrypted local cache for offline mode
5. Add permissioned automation:
   - scoped command approval
   - audit logs
   - rollback-aware workflows
6. Split runtime into service processes:
   - gateway
   - conversation engine
   - memory service
   - automation executor
   - multimodal inference workers
7. Add desktop shell:
   - Tauri for lightweight cross-platform packaging
   - richer local microphone and OS integration
