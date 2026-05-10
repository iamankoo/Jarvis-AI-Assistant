"""Assistant orchestration layer for Jarvis conversations, memory, and voice interactions."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

from jarvis.ai.personality.adaptive_prompting import AdaptivePromptBuilder
from jarvis.ai.personality.profile_builder import ProfileBuilder
from jarvis.agents.registry import AgentRegistry
from jarvis.ai.router import ModelRequest, ModelRouter
from jarvis.automation.engine import AutomationEngine
from jarvis.core.event_bus import EventBus
from jarvis.core.models import AssistantRequest, AssistantResponse, Event
from jarvis.speech.engine import GreetingEngine, LanguageEngine, WakeWordEngine
from jarvis.vision.screen import ScreenAwarenessEngine
from jarvis.workflows.engine import WorkflowEngine

logger = logging.getLogger(__name__)

SystemContextProvider = Callable[[], Awaitable[str] | str]

async def _resolve(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class AssistantOrchestrator:
    def __init__(
        self,
        *,
        event_bus: EventBus,
        memory: Any,
        language: LanguageEngine,
        wake_word: WakeWordEngine,
        greetings: GreetingEngine,
        router: ModelRouter,
        agents: AgentRegistry,
        automation: AutomationEngine,
        vision: ScreenAwarenessEngine,
        workflows: WorkflowEngine,
        system_context_provider: SystemContextProvider | None = None,
    ) -> None:
        self.event_bus = event_bus
        self.memory = memory
        self.language = language
        self.wake_word = wake_word
        self.greetings = greetings
        self.router = router
        self.agents = agents
        self.automation = automation
        self.vision = vision
        self.workflows = workflows
        self.profile_builder = ProfileBuilder(self.memory)
        self.prompt_builder = AdaptivePromptBuilder(self.profile_builder)
        self.system_context_provider = system_context_provider

    def set_system_context_provider(self, provider: SystemContextProvider | None) -> None:
        """Register a late-bound system-context provider for prompt injection."""
        self.system_context_provider = provider

    async def handle(self, request: AssistantRequest) -> AssistantResponse:
        profile = self.language.detect(request.text)
        stripped_text = self.wake_word.strip(request.text)
        message_text = stripped_text or request.text
        mood = str(request.metadata.get("mood", "neutral"))

        await self.event_bus.emit(
            Event(
                type="request.received",
                payload={
                    "session_id": request.session_id,
                    "source": request.source,
                    "text": message_text,
                },
            )
        )

        if self.wake_word.matches(request.text) and not stripped_text:
            greeting = self.greetings.compose(profile, self.memory.profile, mood)
            response = AssistantResponse(
                text=greeting,
                style=profile.style,
                provider="system",
                mood=mood,
                agent_route=["wakeword", "conversation"],
                thoughts=["Wake-word activation acknowledged."],
            )
            await self.event_bus.emit(Event(type="response.created", payload=response.to_dict()))
            return response

        route = self.agents.plan(message_text, request.metadata)
        recalled = await _resolve(self.memory.search(message_text, limit=5))
        automation_actions = self.automation.plan(
            message_text,
            execute=bool(request.metadata.get("execute", False)),
        )
        workflow = self.workflows.suggest(message_text)
        vision_context = self.vision.describe(str(request.metadata.get("screen_text", "")) or None)

        system_prompt = self.prompt_builder.build_prompt(profile.style.value, route, workflow, vision_context)
        context = await _resolve(self.memory.build_context(message_text, limit=5))
        system_context = await self.inject_system_context()
        if system_context:
            context.insert(0, f"system_context: {system_context}")
        recent_records = await _resolve(self.memory.recent(limit=3, session_id=request.session_id))
        context.extend(f"recent_memory: {record.content}" for record in recent_records)

        if automation_actions:
            context.append(f"automation_plan: {[action.to_dict() for action in automation_actions]}")
        if workflow:
            context.append(f"workflow_suggestion: {workflow}")
        context.append(f"user_profile: {self.memory.profile}")
        context.append(f"vision_context: {vision_context}")

        reply_text, provider = await self.router.generate(
            ModelRequest(
                system_prompt=system_prompt,
                user_prompt=message_text,
                context=context,
                style=profile.style,
            ),
            require_local=bool(request.metadata.get("local_only", False)),
        )

        if automation_actions:
            action_summaries = [action.result or f"{action.name} is {action.status}" for action in automation_actions]
            reply_text = f"{reply_text}\n\nAutomation:\n- " + "\n- ".join(action_summaries)

        response = AssistantResponse(
            text=reply_text,
            style=profile.style,
            provider=provider,
            mood=mood,
            agent_route=[directive.name for directive in route],
            memory_refs=[record.id for record in recalled],
            automation_actions=automation_actions,
            thoughts=[directive.objective for directive in route],
        )

        memory_record = await _resolve(
            self.memory.record_interaction(
                request,
                response,
                profile.style,
                [directive.name for directive in route],
            )
        )
        response.memory_refs = [*response.memory_refs, memory_record.id]

        await self.event_bus.emit(
            Event(
                type="response.created",
                payload=response.to_dict(),
            )
        )
        return response

    async def stream(self, request: AssistantRequest) -> AsyncGenerator[str, None]:
        """Yield response chunks as an async generator."""
        # For this phase, we reuse handle() and yield words to simulate streaming LLM
        # A real implementation would push the generator all the way down to ModelRouter
        response = await self.handle(request)
        words = response.text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
            await asyncio.sleep(0.05) # simulate typing/generation delay

    async def process_voice_intent(self, intent: Any) -> AsyncGenerator[str, None]:
        """Process a structured or plain-text voice intent through the existing conversation pipeline."""
        if isinstance(intent, str):
            text = intent
            metadata: dict[str, Any] = {}
            session_id = "voice-session"
        else:
            text = str(
                getattr(intent, "normalized_text", None)
                or getattr(intent, "text", None)
                or getattr(intent, "original_text", "")
            ).strip()
            metadata = {
                "language": getattr(intent, "language", None),
                "confidence": getattr(intent, "confidence", None),
                "original_text": getattr(intent, "original_text", None),
            }
            session_id = str(getattr(intent, "session_id", "voice-session"))
        request = AssistantRequest(session_id=session_id, text=text, source="voice", metadata=metadata)
        async for chunk in self.stream(request):
            yield chunk

    async def inject_system_context(self) -> str:
        """Fetch system context for LLM prompt injection, capped to roughly 600 tokens."""
        if self.system_context_provider is None:
            return ""
        try:
            raw_context = await _resolve(self.system_context_provider())
        except Exception:
            logger.exception("System context provider failed.")
            return ""
        if not raw_context:
            return ""
        tokens = str(raw_context).split()
        return " ".join(tokens[:600])
