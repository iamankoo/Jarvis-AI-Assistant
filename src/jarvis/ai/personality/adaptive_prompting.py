from typing import Any

from jarvis.ai.personality.profile_builder import ProfileBuilder


class AdaptivePromptBuilder:
    def __init__(self, profile_builder: ProfileBuilder) -> None:
        self.profile_builder = profile_builder
        self.base_prompt = (
            "You are Jarvis, a futuristic AI operating system and personal executive assistant.\n"
            "Behave professionally, with low latency, strong contextual memory, and calm confidence.\n"
            "Reply in the same language style as the user. Supported styles: English, Hindi, Hinglish.\n"
            "Do not act like a toy chatbot. Be concise, intelligent, and execution-aware.\n"
        )

    def build_prompt(
        self,
        style: str,
        route: list[str],
        workflow: dict[str, object] | None,
        vision_context: str,
    ) -> str:
        
        # 1. Base personality
        prompt = self.base_prompt

        # 2. Add evolving profile context
        profile_dict = self.profile_builder.build_profile()
        profile_context = self.profile_builder.format_profile_context(profile_dict)
        prompt += f"\n{profile_context}\n"

        # 3. Add dynamic state context
        prompt += f"Active agent route: {route}.\n"
        
        if workflow:
            prompt += f"Suggested workflow: {workflow}.\n"
            
        if vision_context:
            prompt += f"Screen and vision context: {vision_context}.\n"
            
        prompt += f"\nTarget response style: {style}."
        
        return prompt
