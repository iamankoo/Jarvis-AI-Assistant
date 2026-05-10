import os
from fastapi import APIRouter, HTTPException, Depends
from typing import Any

from jarvis.runtime import JarvisRuntime
from jarvis.learning.feedback_engine import FeedbackEngine

# We need to pass runtime to the router, so we'll use a factory
def create_debug_router(runtime: JarvisRuntime) -> APIRouter:
    router = APIRouter(prefix="/api/debug", tags=["debug"])

    def verify_debug_enabled() -> None:
        if os.environ.get("DEBUG_MEMORY_ENDPOINTS", "false").lower() != "true":
            raise HTTPException(status_code=403, detail="Debug endpoints are disabled")

    @router.get("/memory/ranking", dependencies=[Depends(verify_debug_enabled)])
    async def debug_ranking(query: str, limit: int = 5) -> dict[str, Any]:
        results = await runtime.memory.debug_search(query, limit=limit)
        return {"query": query, "results": results}

    @router.get("/memory/search", dependencies=[Depends(verify_debug_enabled)])
    async def debug_search(query: str, limit: int = 5) -> dict[str, Any]:
        # Just standard search to see what orchestrator sees
        results = await runtime.memory.search(query, limit=limit)
        return {"query": query, "results": [r.to_dict() for r in results]}

    @router.get("/memory/profile", dependencies=[Depends(verify_debug_enabled)])
    async def debug_profile() -> dict[str, Any]:
        return runtime.memory.profile

    @router.get("/prompt", dependencies=[Depends(verify_debug_enabled)])
    async def debug_prompt(style: str = "english", route: str = "conversation") -> dict[str, Any]:
        # Generates the prompt that would be sent to the LLM
        prompt = runtime.orchestrator.prompt_builder.build_prompt(
            style=style,
            route=[route],
            workflow=None,
            vision_context=""
        )
        return {"adaptive_prompt": prompt}

    @router.post("/memory/{memory_id}/feedback", dependencies=[Depends(verify_debug_enabled)])
    async def debug_feedback(memory_id: str, score_delta: float) -> dict[str, Any]:
        engine = FeedbackEngine(runtime.memory)
        record = await engine.process_explicit_feedback(memory_id, score_delta)
        if not record:
            raise HTTPException(status_code=404, detail="Memory not found")
        return record.to_dict()

    @router.get("/compression", dependencies=[Depends(verify_debug_enabled)])
    async def debug_compression(query: str) -> dict[str, Any]:
        memories = await runtime.memory.search(query, limit=5)
        context_strings = [f"[{record.category}] {record.content}" for record in memories]
        compressed = runtime.memory.compressor.compress_context(context_strings)
        return {
            "original_count": len(context_strings),
            "compressed_count": len(compressed),
            "compressed_context": compressed
        }

    @router.get("/system-health", dependencies=[Depends(verify_debug_enabled)])
    async def debug_health() -> dict[str, Any]:
        try:
            # Check SQLite
            profile = runtime.memory.profile
            db_ok = True
        except Exception:
            db_ok = False
            
        try:
            # Check Vector DB
            runtime.memory.embedding_service.embed_text("test")
            vector_ok = True
        except Exception:
            vector_ok = False
            
        return {
            "sqlite_healthy": db_ok,
            "vector_store_healthy": vector_ok,
            "profile_interactions": profile.get("interaction_count", 0) if db_ok else 0
        }

    return router
