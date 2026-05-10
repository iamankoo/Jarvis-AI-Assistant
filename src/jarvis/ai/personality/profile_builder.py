from typing import Any

from jarvis.ai.personality.personality_engine import PersonalityEngine


class ProfileBuilder:
    def __init__(self, memory_service: Any) -> None:
        self.memory_service = memory_service
        self.personality_engine = PersonalityEngine()

    def build_profile(self) -> dict[str, Any]:
        """
        Reads raw profile metrics from MemoryService and constructs a comprehensive
        user profile dict for the adaptive prompt.
        """
        raw_profile = self.memory_service.profile
        
        # Determine language preference based on interaction counts
        language_counts = raw_profile.get("language_counts", {})
        preferred_style = raw_profile.get("preferred_style", "english")
        
        # Convert habit counts to a string summary
        habit_counts = raw_profile.get("habit_counts", {})
        top_habits = sorted(habit_counts.items(), key=lambda item: item[1], reverse=True)[:5]
        habits_list = [f"{tag} ({count})" for tag, count in top_habits]
        
        profile = {
            "preferred_style": preferred_style,
            "interaction_count": raw_profile.get("interaction_count", 0),
            "top_habits": habits_list,
            "language_counts": language_counts,
        }
        
        return self.personality_engine.audit_profile(profile)

    def format_profile_context(self, profile: dict[str, Any]) -> str:
        """
        Formats the profile into a string for the system prompt.
        """
        context = (
            f"User Profile Context:\n"
            f"- Preferred Language Style: {profile['preferred_style']}\n"
            f"- Total Interactions: {profile['interaction_count']}\n"
        )
        if profile['top_habits']:
            context += f"- Top Habits/Topics: {', '.join(profile['top_habits'])}\n"
            
        return context
