"""FastAPI server composition for Jarvis."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from jarvis import __version__
from jarvis.api.schemas import ChatRequest, MemoryCreateRequest, MemoryUpdateRequest, VoiceControlRequest, WakeRequest
from jarvis.api.debug_router import create_debug_router
from jarvis.runtime import JarvisRuntime


def create_app(runtime: JarvisRuntime) -> FastAPI:
    app = FastAPI(title="Jarvis OS", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.mount("/assets", StaticFiles(directory=runtime.settings.ui_dir), name="assets")
    
    app.include_router(create_debug_router(runtime))

    @app.on_event("startup")
    async def on_startup() -> None:
        await runtime.startup()

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(runtime.settings.ui_dir / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "environment": runtime.settings.environment,
            "provider_default": runtime.settings.default_provider,
        }

    @app.get("/api/state")
    async def state() -> dict[str, object]:
        return await runtime.state_snapshot()

    @app.get("/api/voice")
    async def voice_state() -> dict[str, object]:
        return runtime.voice.snapshot()

    @app.post("/api/chat")
    async def chat(payload: ChatRequest) -> dict[str, object]:
        response = await runtime.process_text(
            session_id=payload.session_id,
            text=payload.text,
            source="api",
            metadata={
                "execute": payload.execute,
                "mood": payload.mood,
                "local_only": payload.local_only,
                "screen_text": payload.screen_text,
            },
        )
        return response.to_dict()

    @app.post("/api/wake")
    async def wake(payload: WakeRequest) -> dict[str, object]:
        response = await runtime.wake(mood=payload.mood, session_id=payload.session_id)
        return response.to_dict()

    @app.post("/api/voice/start")
    async def voice_start(payload: VoiceControlRequest) -> dict[str, object]:
        return await runtime.voice.start(session_id=payload.session_id, mood=payload.mood)

    @app.post("/api/voice/stop")
    async def voice_stop() -> dict[str, object]:
        return await runtime.voice.stop()

    @app.post("/api/voice/interrupt")
    async def voice_interrupt() -> dict[str, object]:
        return await runtime.voice.interrupt()

    @app.get("/api/memory")
    async def memory(limit: int = 20) -> dict[str, object]:
        return await runtime.memory.snapshot(limit=limit)

    @app.post("/api/memory")
    async def create_memory(payload: MemoryCreateRequest) -> dict[str, object]:
        record = await runtime.memory.remember(
            payload.content,
            category=payload.category,
            importance_score=payload.importance,
            tags=payload.tags,
            attributes=payload.attributes,
        )
        return record.to_dict()

    @app.patch("/api/memory/{memory_id}")
    async def update_memory(memory_id: str, payload: MemoryUpdateRequest) -> dict[str, object]:
        record = await runtime.memory.update(
            memory_id,
            content=payload.content,
            importance=payload.importance,
            tags=payload.tags,
        )
        if record is None:
            raise HTTPException(status_code=404, detail="Memory not found")
        return record.to_dict()

    @app.delete("/api/memory/{memory_id}")
    async def delete_memory(memory_id: str) -> dict[str, bool]:
        deleted = await runtime.memory.delete(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"deleted": True}

    @app.websocket("/ws/events")
    async def events_socket(websocket: WebSocket) -> None:
        await websocket.accept()
        queue = runtime.event_bus.subscribe()
        try:
            for item in runtime.event_bus.history(limit=20):
                await websocket.send_json(item.to_dict())
            while True:
                item = await queue.get()
                await websocket.send_json(item.to_dict())
        except WebSocketDisconnect:
            pass
        finally:
            runtime.event_bus.unsubscribe(queue)

    return app
