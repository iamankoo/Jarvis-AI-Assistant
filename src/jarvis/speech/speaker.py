from __future__ import annotations

import asyncio
import logging
import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from jarvis.core.models import LanguageStyle


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SpeechJob:
    id: str
    text: str
    language: LanguageStyle
    voice_name: str | None
    rate: int
    volume: float
    future: Future[None]


class SpeakerEngine:
    def __init__(
        self,
        *,
        preferred_voice_name: str | None = None,
        default_rate: int = 175,
        default_volume: float = 1.0,
    ) -> None:
        self.preferred_voice_name = preferred_voice_name
        self.default_rate = default_rate
        self.default_volume = default_volume
        self._queue: queue.Queue[SpeechJob | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._shutdown = threading.Event()
        self._speaking = threading.Event()
        self._engine: Any | None = None
        self._last_error: str | None = None

    def _ensure_worker(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run_worker, name="jarvis-speaker", daemon=True)
        self._worker.start()

    def _run_worker(self) -> None:
        try:
            import pyttsx3  # type: ignore

            engine = pyttsx3.init()
            self._engine = engine
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("Speaker engine unavailable: %s", exc)
            self._engine = None
            engine = None

        while not self._shutdown.is_set():
            job = self._queue.get()
            if job is None:
                break
            if engine is None:
                job.future.set_exception(RuntimeError(self._last_error or "Speaker engine unavailable"))
                continue
            try:
                self._speaking.set()
                self._configure_engine(engine, job)
                engine.say(job.text.replace("\n", " "))
                engine.runAndWait()
                if not job.future.done():
                    job.future.set_result(None)
            except Exception as exc:
                if not job.future.done():
                    job.future.set_exception(exc)
            finally:
                self._speaking.clear()

        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass

    def _configure_engine(self, engine: Any, job: SpeechJob) -> None:
        engine.setProperty("rate", job.rate)
        engine.setProperty("volume", job.volume)
        voices = list(engine.getProperty("voices") or [])
        selected_id = None

        search_terms = []
        if job.voice_name:
            search_terms.append(job.voice_name.lower())
        if self.preferred_voice_name:
            search_terms.append(self.preferred_voice_name.lower())
        if job.language == LanguageStyle.HINDI:
            search_terms.extend(["hindi", "heera", "india"])
        elif job.language == LanguageStyle.HINGLISH:
            search_terms.extend(["india", "english", "zira", "david"])
        else:
            search_terms.extend(["english", "zira", "david"])

        for voice in voices:
            voice_blob = " ".join(
                str(value).lower()
                for value in (
                    getattr(voice, "id", ""),
                    getattr(voice, "name", ""),
                    getattr(voice, "languages", ""),
                )
            )
            if any(term and term in voice_blob for term in search_terms):
                selected_id = getattr(voice, "id", None)
                break

        if selected_id:
            engine.setProperty("voice", selected_id)

    async def speak(
        self,
        text: str,
        *,
        language: LanguageStyle = LanguageStyle.ENGLISH,
        voice_name: str | None = None,
        rate: int | None = None,
        volume: float | None = None,
    ) -> None:
        self._ensure_worker()
        loop = asyncio.get_running_loop()
        future: Future[None] = Future()
        self._queue.put(
            SpeechJob(
                id=uuid4().hex,
                text=text,
                language=language,
                voice_name=voice_name,
                rate=rate or self.default_rate,
                volume=volume if volume is not None else self.default_volume,
                future=future,
            )
        )
        await asyncio.wrap_future(future, loop=loop)

    async def stop(self) -> None:
        await asyncio.to_thread(self.stop_sync)

    def stop_sync(self) -> None:
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
        while True:
            try:
                pending = self._queue.get_nowait()
            except queue.Empty:
                break
            if pending is not None and not pending.future.done():
                pending.future.cancel()

    def snapshot(self) -> dict[str, object]:
        return {
            "available": self._engine is not None or (self._worker is None and self._last_error is None),
            "initialized": self._worker is not None,
            "is_speaking": self._speaking.is_set(),
            "preferred_voice_name": self.preferred_voice_name,
            "rate": self.default_rate,
            "volume": self.default_volume,
            "last_error": self._last_error,
        }
