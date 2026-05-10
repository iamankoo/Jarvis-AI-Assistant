# Jarvis OS

Jarvis OS is a production-oriented foundation for a voice-first, memory-aware, automation-capable AI assistant platform inspired by JARVIS. The repo is built as a modular operating layer rather than a thin chatbot wrapper, with clean boundaries for orchestration, speech, memory, automation, multimodal context, and future agent expansion.

## What is implemented

- Modular Python application layout under `src/jarvis`
- FastAPI control plane with REST endpoints and websocket event streaming
- Assistant orchestrator that combines:
  - multilingual language detection for English, Hindi, and Hinglish
  - wake-word routing
  - dynamic greetings
  - persistent memory with semantic recall
  - agent planning and internal routing
  - automation intent planning
  - model-provider routing with fallback
- Voice subsystem with:
  - passive microphone listening
  - wake-word detection from live transcripts
  - faster-whisper first STT pipeline
  - SpeechRecognition fallback STT path
  - pyttsx3-based queued TTS
  - voice runtime control through API, CLI, and dashboard
  - websocket events for `voice.*` and `speech.*` status
- Persistent memory store with:
  - importance scoring
  - editing and deletion
  - knowledge-graph-style tag relationships
  - user preference and habit tracking
  - voice interaction profile updates
- Dashboard UI shell with:
  - live activity stream
  - chat console
  - voice runtime controls
  - system capability overview
  - memory timeline
- Plugin discovery model and example plugin manifest
- Unit tests for language detection, memory, plugins, and voice loop flow

## Architecture

```text
Jarvis/
|-- docs/
|-- plugins/
|-- src/jarvis/
|   |-- agents/
|   |-- ai/
|   |-- api/
|   |-- automation/
|   |-- core/
|   |-- memory/
|   |-- plugins/
|   |-- security/
|   |-- speech/
|   |-- ui/
|   |-- vision/
|   `-- workflows/
|-- tests/
|-- .env.example
|-- jarvis.py
`-- pyproject.toml
```

Detailed architecture notes live in [docs/architecture.md](/C:/Users/iaman/Desktop/Anni-Personal/x-Zone/Project/Jarvis/docs/architecture.md).

## Quick start

1. Create a virtual environment and install dependencies.
2. Copy `.env.example` to `.env` and add provider keys as needed.
3. Install voice extras if you want the microphone loop:

```powershell
python -m pip install -e .[voice]
```

4. Run the server:

```powershell
python jarvis.py serve
```

5. Open [http://127.0.0.1:8787](http://127.0.0.1:8787)

## Voice runtime

Start the background voice loop from the dashboard or CLI:

```powershell
python jarvis.py voice
python jarvis.py voice --once
```

Voice control endpoints:

- `GET /api/voice`
- `POST /api/voice/start`
- `POST /api/voice/stop`
- `POST /api/voice/interrupt`

Voice websocket events include:

- `voice.started`
- `voice.listening`
- `voice.transcribing`
- `voice.transcribed`
- `voice.processing`
- `voice.speaking`
- `speech.started`
- `speech.ended`
- `voice.error`

## Current voice notes

- `faster-whisper` is the primary STT path. On first real use it may need model files downloaded or cached locally.
- If whisper initialization fails, Jarvis falls back to `SpeechRecognition` for transcription.
- On this machine, `webrtcvad` was not installable, so the listener automatically falls back to an energy-based silence detector.
- `pyttsx3` is the default offline TTS layer. Actual Hindi voice quality depends on the voices available in the host OS.
- The speech stack is half-duplex right now: it supports stop/interrupt control and non-overlapping playback, but not true full-duplex barge-in streaming yet.

## Text commands

Single-turn CLI processing is also available:

```powershell
python jarvis.py chat "Hello Jarvis"
python jarvis.py chat "Search AI orchestration news" --execute
```

## Security note

The old prototype contained an API key directly in source. That has been removed from the codebase and replaced with environment-based configuration. Any previously exposed key should be rotated immediately.

## Next implementation phases

- Edge TTS, Piper, or ElevenLabs voice adapters for higher quality speech
- True streaming STT/TTS with barge-in audio interruption
- Porcupine or openWakeWord for low-CPU audio wake-word detection
- Local vector database integration with ChromaDB or Qdrant
- Live desktop control adapters using Playwright, PyAutoGUI, and OS-native APIs
- Webcam emotion and identity recognition
- Permissioned automation approval flows
- Tauri or Electron desktop shell
- Mobile companion and cloud sync layer
