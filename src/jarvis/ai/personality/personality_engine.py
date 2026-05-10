from typing import Any


class PersonalityEngine:
    def __init__(self) -> None:
        # Boundaries to ensure the assistant remains professional
        self.forbidden_traits = ["rude", "lazy", "arrogant", "unhelpful", "sarcastic"]
        self.core_traits = ["professional", "concise", "helpful", "intelligent"]

    def audit_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        """
        Audits the evolving profile to ensure it hasn't drifted into
        forbidden personality traits through bad feedback loops.
        """
        top_habits = profile.get("top_habits", [])
        
        # Remove any habits/topics that match forbidden traits
        safe_habits = []
        for habit in top_habits:
            is_safe = True
            for trait in self.forbidden_traits:
                if trait in habit.lower():
                    is_safe = False
                    break
            if is_safe:
                safe_habits.append(habit)
                
        profile["top_habits"] = safe_habits
        return profile
