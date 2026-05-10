"""Runtime assembly for the Jarvis operating system."""

from __future__ import annotations

import time
from typing import Any

from jarvis.agents.registry import AgentRegistry
from jarvis.ai.router import ModelRouter
from jarvis.automation.engine import AutomationEngine
from jarvis.config import JarvisSettings, load_settings
from jarvis.core.event_bus import EventBus
from jarvis.core.models import AssistantRequest, Event
from jarvis.core.orchestrator import AssistantOrchestrator
from jarvis.memory.memory_service import MemoryService
from jarvis.plugins.manager import PluginManager
from jarvis.speech.conversation_loop import VoiceConversationLoop
from jarvis.speech.engine import GreetingEngine, LanguageEngine, WakeWordEngine
from jarvis.speech.listener import ListenerEngine
from jarvis.speech.speaker import SpeakerEngine
from jarvis.speech.whisper_engine import WhisperTranscriptionEngine
from jarvis.vision.screen import ScreenAwarenessEngine
from jarvis.workflows.engine import WorkflowEngine


class JarvisRuntime:
    """Composes the live Jarvis runtime from modular subsystems."""

    def __init__(self, settings: JarvisSettings) -> None:

        boot_start = time.time()

        print("\n" + "=" * 60)
        print("JARVIS BOOT SEQUENCE STARTED")
        print("=" * 60 + "\n")

        self.settings = settings

        # =========================================================
        # EVENT BUS
        # =========================================================

        print("[BOOT] Initializing EventBus...")
        t = time.time()

        self.event_bus = EventBus()

        print(f"[OK] EventBus initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # MEMORY
        # =========================================================

        print("[BOOT] Initializing MemoryService...")
        t = time.time()

        self.memory = MemoryService(settings.storage_dir)

        print(f"[OK] MemoryService initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # LANGUAGE + WAKE WORD
        # =========================================================

        print("[BOOT] Initializing LanguageEngine...")
        t = time.time()

        self.language = LanguageEngine()

        print(f"[OK] LanguageEngine initialized ({time.time() - t:.2f}s)\n")

        print("[BOOT] Initializing WakeWordEngine...")
        t = time.time()

        self.wake_word = WakeWordEngine(settings.wake_words)

        print(f"[OK] WakeWordEngine initialized ({time.time() - t:.2f}s)\n")

        print("[BOOT] Initializing GreetingEngine...")
        t = time.time()

        self.greetings = GreetingEngine()

        print(f"[OK] GreetingEngine initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # MODEL ROUTER
        # =========================================================

        print("[BOOT] Initializing ModelRouter...")
        t = time.time()

        self.router = ModelRouter(settings)

        print(f"[OK] ModelRouter initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # AGENTS
        # =========================================================

        print("[BOOT] Initializing AgentRegistry...")
        t = time.time()

        self.agents = AgentRegistry()

        print(f"[OK] AgentRegistry initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # AUTOMATION
        # =========================================================

        print("[BOOT] Initializing AutomationEngine...")
        t = time.time()

        self.automation = AutomationEngine(settings)

        print(f"[OK] AutomationEngine initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # VISION
        # =========================================================

        print("[BOOT] Initializing ScreenAwarenessEngine...")
        t = time.time()

        self.vision = ScreenAwarenessEngine()

        print(f"[OK] ScreenAwarenessEngine initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # WORKFLOWS
        # =========================================================

        print("[BOOT] Initializing WorkflowEngine...")
        t = time.time()

        self.workflows = WorkflowEngine(settings.workspace_root)

        print(f"[OK] WorkflowEngine initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # PLUGINS
        # =========================================================

        print("[BOOT] Initializing PluginManager...")
        t = time.time()

        self.plugins = PluginManager(settings.plugin_dir)

        print(f"[OK] PluginManager initialized ({time.time() - t:.2f}s)\n")

        print("[BOOT] Discovering plugins...")
        t = time.time()

        self.plugins.discover()

        print(f"[OK] Plugin discovery completed ({time.time() - t:.2f}s)\n")

        # =========================================================
        # ORCHESTRATOR
        # =========================================================

        print("[BOOT] Initializing AssistantOrchestrator...")
        t = time.time()

        self.orchestrator = AssistantOrchestrator(
            event_bus=self.event_bus,
            memory=self.memory,
            language=self.language,
            wake_word=self.wake_word,
            greetings=self.greetings,
            router=self.router,
            agents=self.agents,
            automation=self.automation,
            vision=self.vision,
            workflows=self.workflows,
        )

        print(f"[OK] AssistantOrchestrator initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # VOICE LISTENER
        # =========================================================

        print("[BOOT] Initializing ListenerEngine...")
        t = time.time()

        self.voice_listener = ListenerEngine(
            sample_rate=settings.voice_sample_rate,
            block_ms=settings.voice_block_ms,
            silence_ms=settings.voice_silence_ms,
            max_phrase_seconds=settings.voice_max_phrase_seconds,
            energy_threshold=settings.voice_energy_threshold,
            noise_calibration_seconds=settings.voice_noise_calibration_seconds,
        )

        print(f"[OK] ListenerEngine initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # WHISPER
        # =========================================================

        print("[BOOT] Initializing WhisperTranscriptionEngine...")
        t = time.time()

        self.voice_transcriber = WhisperTranscriptionEngine(
            model_name=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            download_root=settings.storage_dir / "models",
        )

        print(f"[OK] WhisperTranscriptionEngine initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # SPEAKER
        # =========================================================

        print("[BOOT] Initializing SpeakerEngine...")
        t = time.time()

        self.voice_speaker = SpeakerEngine(
            preferred_voice_name=settings.preferred_voice_name,
            default_rate=settings.speech_rate,
            default_volume=settings.speech_volume,
        )

        print(f"[OK] SpeakerEngine initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # VOICE LOOP
        # =========================================================

        print("[BOOT] Initializing VoiceConversationLoop...")
        t = time.time()

        self.voice = VoiceConversationLoop(
            event_bus=self.event_bus,
            wake_word=self.wake_word,
            listener=self.voice_listener,
            transcriber=self.voice_transcriber,
            speaker=self.voice_speaker,
            process_text=self._process_text_for_voice,
            default_session_id=settings.default_session_id,
            command_timeout_seconds=settings.voice_command_timeout_seconds,
            followup_timeout_seconds=settings.voice_followup_timeout_seconds,
            max_followup_turns=settings.voice_max_followup_turns,
        )

        print(f"[OK] VoiceConversationLoop initialized ({time.time() - t:.2f}s)\n")

        # =========================================================
        # BOOT COMPLETE
        # =========================================================

        total_time = time.time() - boot_start

        print("=" * 60)
        print("JARVIS RUNTIME READY")
        print(f"Total boot time: {total_time:.2f}s")
        print("=" * 60 + "\n")

    async def startup(self) -> None:
        """Bring the runtime online and optionally activate passive voice mode."""

        print("[STARTUP] Runtime startup sequence beginning...\n")

        await self.event_bus.emit(
            Event(
                type="system.online",
                payload={
                    "app_name": self.settings.app_name,
                    "wake_words": self.settings.wake_words,
                },
            )
        )

        print("[STARTUP] EventBus online event emitted\n")

        if self.settings.voice_auto_start:
            print("[STARTUP] Auto-starting voice loop...\n")
            await self.voice.start(session_id=self.settings.default_session_id)

        print("[STARTUP] Runtime fully online\n")

    async def process_text(
        self,
        *,
        session_id: str,
        text: str,
        source: str = "text",
        metadata: dict[str, object] | None = None,
    ):
        """Process one user request through the orchestrator."""

        request = AssistantRequest(
            session_id=session_id,
            text=text,
            source=source,
            metadata=metadata or {},
        )

        return await self.orchestrator.handle(request)

    async def state_snapshot(self) -> dict[str, Any]:
        """Build an async-safe runtime state snapshot for APIs and telemetry."""

        return {
            "settings": self.settings.redacted_dict(),
            "profile": await self.memory.profile_snapshot(),
            "plugins": self.plugins.snapshot(),
            "capabilities": {
                "voice": [
                    "wake-word routing",
                    "language detection",
                    "dynamic greetings",
                    "microphone capture",
                    "speech-to-text",
                    "text-to-speech",
                    "stream-ready interfaces",
                ],
                "memory": [
                    "persistent SQLite memory",
                    "semantic retrieval",
                    "adaptive profile context",
                    "hybrid ranking",
                    "vector fallback handling",
                ],
                "automation": [
                    "open app",
                    "open url",
                    "search web",
                    "clipboard access",
                ],
                "vision": self.vision.capabilities(),
                "models": list(self.router.providers.keys()),
            },
            "voice": self.voice.snapshot(),
        }

    def state(self) -> dict[str, object]:
        """Compatibility wrapper for synchronous callers."""

        return {
            "settings": self.settings.redacted_dict(),
            "profile": self.memory.profile,
            "plugins": self.plugins.snapshot(),
            "capabilities": {
                "voice": [
                    "wake-word routing",
                    "language detection",
                    "dynamic greetings",
                    "microphone capture",
                    "speech-to-text",
                    "text-to-speech",
                    "stream-ready interfaces",
                ],
                "memory": [
                    "persistent SQLite memory",
                    "semantic retrieval",
                    "adaptive profile context",
                    "hybrid ranking",
                    "vector fallback handling",
                ],
                "automation": [
                    "open app",
                    "open url",
                    "search web",
                    "clipboard access",
                ],
                "vision": self.vision.capabilities(),
                "models": list(self.router.providers.keys()),
            },
            "voice": self.voice.snapshot(),
        }

    async def _process_text_for_voice(
        self,
        session_id: str,
        text: str,
        source: str,
        metadata: dict[str, object] | None = None,
    ):
        return await self.process_text(
            session_id=session_id,
            text=text,
            source=source,
            metadata=metadata,
        )

    async def wake(
        self,
        *,
        mood: str = "neutral",
        session_id: str | None = None,
    ):
        """Trigger the wake-word greeting flow without microphone input."""

        text = self.settings.wake_words[0]

        return await self.process_text(
            session_id=session_id or self.settings.default_session_id,
            text=text,
            source="wakeword",
            metadata={"mood": mood},
        )


def build_runtime(
    settings: JarvisSettings | None = None,
) -> JarvisRuntime:
    """Construct a fully wired Jarvis runtime."""

    print("[BOOT] Building Jarvis runtime...\n")

    runtime = JarvisRuntime(settings or load_settings())

    print("[BOOT] Runtime build completed successfully.\n")

    return runtime