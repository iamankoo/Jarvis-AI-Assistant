"""Phase 10 integration entrypoint for the Jarvis realtime cognitive operating system."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import suppress
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Awaitable, Callable

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

import jarvis.api.dashboard as dashboard_module
from jarvis import __version__
from jarvis.api.dashboard import DashboardStreamer, router as dashboard_router
from jarvis.config import JarvisSettings, load_settings
from jarvis.core.models import AssistantRequest, Event, LanguageStyle
from jarvis.memory.adaptive_engine import AdaptiveEngine
from jarvis.os_infra.events import EventBus
from jarvis.runtime import JarvisRuntime, build_runtime
from jarvis.speech.multilingual import MultilingualEngine

logger = logging.getLogger("jarvis.main")


class ComponentHealth(BaseModel):
    """Component health snapshot for the `/health` endpoint."""

    wake_engine: str = "offline"
    voice_pipeline: str = "offline"
    tts: str = "offline"
    orchestrator: str = "offline"
    memory: str = "offline"
    automation: str = "offline"


class HealthResponse(BaseModel):
    """Top-level service health response."""

    status: str
    components: ComponentHealth
    uptime_seconds: int
    version: str


class TTSEngine:
    """Async TTS bridge that wraps the existing Jarvis speaker engine."""

    def __init__(self, runtime: JarvisRuntime) -> None:
        self.runtime = runtime
        self._healthy = True
        self._last_error: str | None = None

    async def warm_up(self) -> bool:
        """Best-effort warm-up that never crashes startup."""
        try:
            snapshot = self.runtime.voice_speaker.snapshot()
            self._healthy = bool(snapshot.get("available", True))
            self._last_error = snapshot.get("last_error") if isinstance(snapshot, dict) else None
            return self._healthy
        except Exception as exc:
            self._healthy = False
            self._last_error = str(exc)
            logger.exception("TTS warm-up failed.")
            return False

    async def play(
        self,
        text: str,
        *,
        language: LanguageStyle = LanguageStyle.ENGLISH,
    ) -> AsyncGenerator[bytes, None]:
        """Speak text and expose an async generator interface for tests and future stream adapters."""
        await self.runtime.voice_speaker.speak(text, language=language)
        yield text.encode("utf-8")

    async def stop(self) -> None:
        await self.runtime.voice_speaker.stop()

    def health(self) -> str:
        return "ok" if self._healthy else "error"


class FallbackSystemMonitor:
    """Graceful fallback monitor used when OS-level monitoring dependencies are unavailable."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._tasks: list[asyncio.Task[Any]] = []
        self._last_snapshot: dict[str, Any] = {}

    def start(self) -> None:
        if not self._tasks:
            self._tasks.append(asyncio.create_task(self._heartbeat()))

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    async def _heartbeat(self) -> None:
        while True:
            self._last_snapshot = {
                "cpu_percent": 0.0,
                "ram_percent": 0.0,
                "battery": 100,
                "window": "Unknown",
                "internet": True,
            }
            await asyncio.sleep(5)

    def get_context_snapshot(self) -> str:
        return "CPU 0%, RAM 0%, Battery 100%. Active: Unknown. Internet: connected."


class NullWakeWordEngine:
    """Passive wake-word placeholder that preserves the integration contract when realtime audio is unavailable."""

    def __init__(self) -> None:
        self.callback: Callable[[Any | None], Awaitable[None] | None] | None = None
        self._active = False

    async def start(self) -> None:
        self._active = True

    async def stop(self) -> None:
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active


class NullDesktopAgent:
    """Safe no-op desktop automation fallback."""

    async def open_app(self, target: str | None) -> str:
        return f"Desktop automation is unavailable for {target or 'the requested app'}."


class NullBrowserAgent:
    """Safe no-op browser automation fallback."""

    async def open_url(self, target: str | None) -> str:
        return f"Browser automation is unavailable for {target or 'the requested URL'}."


class NullWorkflowEngine:
    """Safe no-op workflow fallback."""

    async def execute(self, target: str | None) -> str:
        return f"Workflow execution is unavailable for {target or 'the requested workflow'}."


class NullDashboardStreamer:
    """Graceful dashboard fallback when the richer streamer cannot be created."""

    def __init__(self) -> None:
        self._loop_task: asyncio.Task[Any] | None = None

    def start(self) -> None:
        return None

    async def stop(self) -> None:
        if self._loop_task:
            self._loop_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._loop_task


class VoicePipelineBridge:
    """Phase 10 voice-loop bridge that reuses the current Jarvis runtime and orchestrator."""

    def __init__(
        self,
        *,
        runtime: JarvisRuntime,
        language_processor: MultilingualEngine,
        intent_router: Any,
        tts: TTSEngine,
        idle_timeout_seconds: int,
    ) -> None:
        self.runtime = runtime
        self.language_processor = language_processor
        self.intent_router = intent_router
        self.tts = tts
        self.idle_timeout_seconds = idle_timeout_seconds
        self._active = False
        self._last_interaction = time.monotonic()
        self._idle_task: asyncio.Task[Any] | None = None

    @property
    def is_active(self) -> bool:
        return self._active

    async def start(self) -> None:
        if self._active:
            return
        self._active = True
        self._last_interaction = time.monotonic()
        if self._idle_task is None or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._idle_watchdog())

    async def stop(self) -> None:
        self._active = False
        if self._idle_task:
            self._idle_task.cancel()
            await asyncio.gather(self._idle_task, return_exceptions=True)
            self._idle_task = None
        await self.runtime.voice_speaker.stop()

    async def handle_wake_event(self) -> None:
        await self.start()
        greeting = await self.runtime.wake(session_id=self.runtime.settings.default_session_id)
        async for _ in self.tts.play(greeting.text, language=greeting.style):
            pass
        self._last_interaction = time.monotonic()

    async def process_transcript(self, transcript: str) -> str:
        """Route voice transcripts through multilingual processing, automation, or conversation orchestration."""
        await self.start()
        self._last_interaction = time.monotonic()
        result = self.language_processor.process(transcript)
        if result.action:
            reply = await self.intent_router.route(result.action, result.target)
            async for _ in self.tts.play(reply, language=self._language_style_for(result.language)):
                pass
            return reply

        chunks: list[str] = []
        async for chunk in self.runtime.orchestrator.process_voice_intent(result):
            chunks.append(chunk)
        reply_text = "".join(chunks).strip()
        if reply_text:
            async for _ in self.tts.play(reply_text, language=self._language_style_for(result.language)):
                pass
        return reply_text

    async def _idle_watchdog(self) -> None:
        try:
            while self._active:
                if time.monotonic() - self._last_interaction >= self.idle_timeout_seconds:
                    self._active = False
                    logger.info("Voice pipeline returned to passive mode after idle timeout.")
                    return
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            return

    def _language_style_for(self, language: str) -> LanguageStyle:
        lowered = language.lower()
        if lowered == "hindi":
            return LanguageStyle.HINDI
        if lowered == "hinglish":
            return LanguageStyle.HINGLISH
        return LanguageStyle.ENGLISH


class JarvisSystem:
    """Production-style integration shell that wires the existing Jarvis runtime into a final Phase 10 boot flow."""

    def __init__(self, settings: JarvisSettings | None = None) -> None:
        load_dotenv()
        self.settings = settings or load_settings()
        self.runtime = build_runtime(self.settings)
        self.bus = EventBus()
        self.system_monitor = self._build_system_monitor()
        self.adaptive_engine = AdaptiveEngine()
        self.multilingual = MultilingualEngine()
        self.tts = TTSEngine(self.runtime)
        self.router = self._build_intent_router()
        self.desktop = self._build_desktop_agent()
        self.browser = self._build_browser_agent()
        self.workflow = self._build_workflow_engine()
        self.voice_pipeline = VoicePipelineBridge(
            runtime=self.runtime,
            language_processor=self.multilingual,
            intent_router=self.router,
            tts=self.tts,
            idle_timeout_seconds=int(os.getenv("IDLE_TIMEOUT_SECONDS", "300")),
        )
        self.wake_engine = self._build_wake_engine()
        self.proactive = self._build_proactive_engine()
        self.dashboard_streamer = self._build_dashboard_streamer()
        self.health = ComponentHealth()
        self.started_at: float | None = None
        self._started = False
        self._stopping = False
        self._version = __version__
        self._configure_dashboard_streamer()
        self.runtime.orchestrator.set_system_context_provider(self.inject_system_context)

    def _build_system_monitor(self) -> Any:
        try:
            from jarvis.os_infra.system_monitor import SystemMonitor

            return SystemMonitor(self.bus)
        except Exception:
            logger.exception("System monitor unavailable; using fallback monitor.")
            return FallbackSystemMonitor(self.bus)

    def _build_intent_router(self) -> Any:
        from jarvis.automation.intent_router import IntentRouter

        return IntentRouter()

    def _build_desktop_agent(self) -> Any:
        try:
            from jarvis.automation.desktop_agent import DesktopAgent

            return DesktopAgent()
        except Exception:
            logger.exception("Desktop agent unavailable; using safe fallback.")
            return NullDesktopAgent()

    def _build_browser_agent(self) -> Any:
        try:
            from jarvis.automation.browser_agent import BrowserAgent

            return BrowserAgent()
        except Exception:
            logger.exception("Browser agent unavailable; using safe fallback.")
            return NullBrowserAgent()

    def _build_workflow_engine(self) -> Any:
        try:
            from jarvis.automation.workflow_planner import WorkflowPlanner

            return WorkflowPlanner()
        except Exception:
            logger.exception("Workflow engine unavailable; using safe fallback.")
            return NullWorkflowEngine()

    def _build_wake_engine(self) -> Any:
        return NullWakeWordEngine()

    def _build_proactive_engine(self) -> Any:
        from jarvis.ai.proactive_engine import ProactiveEngine

        return ProactiveEngine(
            self.adaptive_engine,
            is_voice_active_cb=lambda: self.voice_pipeline.is_active,
            suggestion_cb=self._handle_proactive_suggestion,
        )

    def _build_dashboard_streamer(self) -> Any:
        try:
            return DashboardStreamer(self.system_monitor, self.bus)
        except Exception:
            logger.exception("Dashboard streamer unavailable; using fallback streamer.")
            return NullDashboardStreamer()

    def _configure_dashboard_streamer(self) -> None:
        dashboard_module.streamer = self.dashboard_streamer

    async def _speak_text(self, text: str, language: LanguageStyle = LanguageStyle.ENGLISH) -> None:
        try:
            stream = self.tts.play(text, language=language)
        except TypeError:
            stream = self.tts.play(text)
        async for _ in stream:
            pass

    async def _handle_proactive_suggestion(self, text: str) -> None:
        await self._speak_text(text)

    async def _handle_wake_event(self, event: Any | None = None) -> None:
        self.proactive.register_activity()
        await self.voice_pipeline.handle_wake_event()

    def _register_intent_routes(self) -> None:
        if getattr(self.router, "_jarvis_routes_registered", False):
            return

        self.router.register("open_app")(self.desktop.open_app)
        self.router.register("open_url")(self.browser.open_url)
        self.router.register("workflow")(self._run_workflow)
        self.router._jarvis_routes_registered = True

    async def _run_workflow(self, target: str | None) -> str:
        return f"Workflow planner is ready for {target or 'the requested task'}."

    async def start(self) -> None:
        if self._started:
            return

        load_dotenv()
        self.started_at = time.monotonic()

        try:
            await self.runtime.startup()
            self.health.orchestrator = "ok"
            self.health.memory = "ok"
        except Exception:
            logger.exception("Runtime startup failed.")
            self.health.orchestrator = "error"
            self.health.memory = "error"

        try:
            self.system_monitor.start()
        except Exception:
            logger.exception("System monitor failed to start.")

        try:
            await self.adaptive_engine.init_db()
        except Exception:
            logger.exception("Adaptive engine initialization failed.")

        try:
            self.health.tts = "ok" if await self.tts.warm_up() else "error"
        except Exception:
            logger.exception("TTS initialization failed.")
            self.health.tts = "error"

        try:
            await self.voice_pipeline.start()
            self.health.voice_pipeline = "ok"
        except Exception:
            logger.exception("Voice pipeline failed to start.")
            self.health.voice_pipeline = "error"

        try:
            self.wake_engine.callback = self._handle_wake_event
            await self.wake_engine.start()
            self.health.wake_engine = "ok"
        except Exception:
            logger.exception("Wake engine failed to start.")
            self.health.wake_engine = "error"

        self._register_intent_routes()
        self.health.automation = "ok"

        try:
            self.proactive.start()
        except Exception:
            logger.exception("Proactive engine failed to start.")

        try:
            self.dashboard_streamer.start()
        except Exception:
            logger.exception("Dashboard streamer failed to start.")

        try:
            greeting = await self.adaptive_engine.generate_greeting()
        except Exception:
            logger.exception("Adaptive greeting generation failed.")
            greeting = "Jarvis online and ready."

        try:
            await self._speak_text(greeting)
        except Exception:
            logger.exception("Startup greeting playback failed.")

        logger.info(
            "JARVIS ONLINE | version=%s | components=%s",
            self._version,
            self.health.model_dump(),
        )
        self._started = True

    async def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True

        with suppress(Exception):
            await self.wake_engine.stop()

        with suppress(Exception):
            await self.voice_pipeline.stop()

        with suppress(Exception):
            await self._speak_text("Going offline. See you soon.")

        with suppress(Exception):
            await self.proactive.stop()

        with suppress(Exception):
            await self.system_monitor.stop()

        with suppress(Exception):
            await self.dashboard_streamer.stop()

        with suppress(Exception):
            self.runtime.memory.sqlite_store.close()

        with suppress(Exception):
            await self.tts.stop()

        with suppress(Exception):
            await self.adaptive_engine.engine.dispose()

        self._started = False
        self._stopping = False
        logger.info("Graceful shutdown complete.")

    async def inject_system_context(self) -> str:
        """Build a bounded system-context string for the orchestrator."""
        system_snapshot = self.system_monitor.get_context_snapshot()
        adaptive_context = ""
        try:
            adaptive_context = await self.adaptive_engine.get_context_injection()
        except Exception:
            logger.exception("Adaptive context injection failed.")
        merged = f"{system_snapshot}\n{adaptive_context}".strip()
        tokens = merged.split()
        return " ".join(tokens[:600])

    def health_snapshot(self) -> dict[str, Any]:
        statuses = list(self.health.model_dump().values())
        if all(status == "ok" for status in statuses):
            status = "ok"
        elif any(status == "ok" for status in statuses):
            status = "degraded"
        else:
            status = "offline"
        uptime = 0 if self.started_at is None else int(max(0.0, time.monotonic() - self.started_at))
        report = HealthResponse(
            status=status,
            components=self.health,
            uptime_seconds=uptime,
            version=self._version,
        )
        return report.model_dump()


jarvis_system = JarvisSystem()

app = FastAPI(title="Jarvis Final Integration", version=__version__)
app.include_router(dashboard_router)


@app.on_event("startup")
async def startup_event() -> None:
    await jarvis_system.start()


@app.on_event("shutdown")
async def shutdown_event() -> None:
    await jarvis_system.stop()


@app.get("/health")
async def health_endpoint() -> dict[str, Any]:
    return jarvis_system.health_snapshot()


def main() -> None:
    """Run the Phase 10 FastAPI integration shell."""
    port = int(os.getenv("DASHBOARD_PORT", "8765"))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
