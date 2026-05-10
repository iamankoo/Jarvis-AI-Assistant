from __future__ import annotations

from jarvis.core.models import AgentDirective


class AgentRegistry:
    def plan(self, text: str, metadata: dict[str, object] | None = None) -> list[AgentDirective]:
        lowered = text.lower()
        route = [
            AgentDirective(
                name="planner",
                objective="Break the request into clear execution steps.",
                reason="Every request passes through the planning agent first.",
                confidence=0.95,
            )
        ]

        intents = {
            "coding": ("coding", {"code", "build", "bug", "refactor", "deploy"}),
            "research": ("research", {"research", "find", "news", "compare", "analyze"}),
            "automation": ("automation", {"open", "search", "send", "launch", "create folder"}),
            "memory": ("memory", {"remember", "preference", "habit", "note"}),
            "vision": ("vision", {"screen", "pdf", "read this", "image", "camera", "webcam"}),
            "scheduler": ("scheduler", {"schedule", "meeting", "calendar", "appointment"}),
        }

        for name, (agent_name, keywords) in intents.items():
            if any(keyword in lowered for keyword in keywords):
                route.append(
                    AgentDirective(
                        name=agent_name,
                        objective=f"Handle the {name} part of the request.",
                        reason=f"Detected {name} intent from the user command.",
                        confidence=0.78,
                    )
                )

        if len(route) == 1:
            route.append(
                AgentDirective(
                    name="conversation",
                    objective="Maintain human-like conversation and contextual reasoning.",
                    reason="No specialist agent was needed beyond general dialogue.",
                    confidence=0.72,
                )
            )

        return route
