import datetime
import logging
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from sqlalchemy import select, func, desc, delete
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from jarvis.memory.adaptive_models import Base, UsageEvent, UserPreference, Routine, PersistentMemory, SuggestionLog

logger = logging.getLogger(__name__)

@dataclass
class PredictedAction:
    action: str
    target: str
    confidence: float

class AdaptiveEngine:
    def __init__(self, db_url: str = "sqlite+aiosqlite:///data/memory/adaptive.db"):
        self.engine = create_async_engine(db_url)
        self.async_session = sessionmaker(self.engine, expire_on_commit=False, class_=AsyncSession)
        self._suppress_suggestions_until = None

    async def init_db(self):
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    # ==========================
    # USAGE PROFILING & ROUTINES
    # ==========================
    async def track_event(self, action: str, target: str, context: Dict[str, Any] = None):
        async with self.async_session() as session:
            event = UsageEvent(action_type=action, target=target, context=context)
            session.add(event)
            await session.commit()
            
        await self._detect_routines(action, target)

    async def _detect_routines(self, action: str, target: str):
        """Simplistic routine detection: if action+target happens 5+ times in the same hour block."""
        now = datetime.datetime.utcnow()
        hour = now.hour
        async with self.async_session() as session:
            # Get count of this action in this hour block
            # For sqlite, extracting hour is slightly complex via ORM, so we fetch recent and filter
            stmt = select(UsageEvent).where(
                UsageEvent.action_type == action,
                UsageEvent.target == target
            ).order_by(desc(UsageEvent.timestamp)).limit(20)
            
            result = await session.execute(stmt)
            events = result.scalars().all()
            
            same_hour_count = sum(1 for e in events if e.timestamp.hour == hour)
            
            if same_hour_count >= 5:
                # Upsert routine
                time_window_start = f"{hour:02d}:00"
                time_window_end = f"{(hour+1)%24:02d}:00"
                
                stmt = select(Routine).where(
                    Routine.time_window_start == time_window_start,
                    Routine.action_pattern == [action, target]
                )
                existing = (await session.execute(stmt)).scalars().first()
                if not existing:
                    routine = Routine(
                        day_of_week=now.weekday(),
                        time_window_start=time_window_start,
                        time_window_end=time_window_end,
                        action_pattern=[action, target],
                        confidence=0.8,
                        occurrences=same_hour_count
                    )
                    session.add(routine)
                else:
                    existing.occurrences += 1
                    existing.confidence = min(0.99, existing.confidence + 0.05)
                await session.commit()

    # ==========================
    # SMART PREDICTIONS
    # ==========================
    async def predict_intent(self, context: Dict[str, Any]) -> Optional[PredictedAction]:
        now = datetime.datetime.utcnow()
        hour = now.hour
        time_window_start = f"{hour:02d}:00"
        
        async with self.async_session() as session:
            stmt = select(Routine).where(
                Routine.time_window_start == time_window_start
            ).order_by(desc(Routine.confidence))
            
            result = await session.execute(stmt)
            routine = result.scalars().first()
            
            if routine and routine.confidence > 0.6:
                return PredictedAction(
                    action=routine.action_pattern[0],
                    target=routine.action_pattern[1],
                    confidence=routine.confidence
                )
        return None

    # ==========================
    # ADAPTIVE RESPONSE STYLE
    # ==========================
    async def learn_preference(self, text: str):
        text = text.lower()
        new_style = None
        if "shorter" in text or "too long" in text or "just do it" in text:
            new_style = "concise"
        elif "explain more" in text or "details" in text:
            new_style = "detailed"
            
        if new_style:
            async with self.async_session() as session:
                stmt = select(UserPreference).where(UserPreference.key == "response_style")
                pref = (await session.execute(stmt)).scalars().first()
                if pref:
                    pref.value = new_style
                else:
                    session.add(UserPreference(key="response_style", value=new_style))
                await session.commit()

    # ==========================
    # RELATIONSHIP MEMORY
    # ==========================
    async def remember(self, fact: str, category: str):
        async with self.async_session() as session:
            mem = PersistentMemory(fact=fact, category=category)
            session.add(mem)
            await session.commit()
            
    async def recall(self, category: str) -> List[str]:
        async with self.async_session() as session:
            stmt = select(PersistentMemory.fact).where(PersistentMemory.category == category)
            result = await session.execute(stmt)
            return list(result.scalars().all())

    # ==========================
    # TIME-AWARE BEHAVIOR
    # ==========================
    def get_time_context(self) -> Dict[str, Any]:
        hour = datetime.datetime.now().hour
        if 6 <= hour < 10:
            return {"mode": "energetic", "volume": 1.0, "greeting": "Good morning! "}
        elif 10 <= hour < 18:
            return {"mode": "focused", "volume": 0.8, "greeting": "Hello. "}
        elif 18 <= hour < 22:
            return {"mode": "relaxed", "volume": 0.7, "greeting": "Good evening! "}
        else:
            return {"mode": "quiet", "volume": 0.4, "greeting": "Late night mode. "}

    async def generate_greeting(self) -> str:
        async with self.async_session() as session:
            # Find last voice command
            stmt = select(UsageEvent.timestamp).where(UsageEvent.action_type == "voice_command").order_by(desc(UsageEvent.timestamp)).limit(1)
            last_event = (await session.execute(stmt)).scalars().first()
            
            time_context = self.get_time_context()
            base_greet = time_context["greeting"]
            
            if not last_event:
                return f"{base_greet} Welcome! I am Jarvis."
                
            delta = datetime.datetime.utcnow() - last_event
            
            if delta.days >= 7:
                return f"{base_greet} Long time no see! It's been a while."
            elif 1 <= delta.days < 7:
                return f"{base_greet} Good to see you, it's been a couple days."
            else:
                return f"{base_greet} Welcome back!"

    # ==========================
    # PROACTIVE SUGGESTIONS
    # ==========================
    def suppress_suggestions(self):
        self._suppress_suggestions_until = datetime.datetime.utcnow() + datetime.timedelta(days=1)
        
    async def can_suggest(self) -> bool:
        now = datetime.datetime.utcnow()
        if self._suppress_suggestions_until and now < self._suppress_suggestions_until:
            return False
            
        async with self.async_session() as session:
            stmt = select(SuggestionLog.timestamp).order_by(desc(SuggestionLog.timestamp)).limit(1)
            last_sugg = (await session.execute(stmt)).scalars().first()
            if last_sugg and (now - last_sugg).total_seconds() < 1800: # 30 mins
                return False
        return True

    async def log_suggestion(self, suggestion: str):
        async with self.async_session() as session:
            session.add(SuggestionLog(suggestion=suggestion))
            await session.commit()

    # ==========================
    # CONTEXT INJECTION
    # ==========================
    async def get_context_injection(self) -> str:
        """Generates system prompt injection (<500 tokens)."""
        time_ctx = self.get_time_context()
        
        async with self.async_session() as session:
            pref_stmt = select(UserPreference)
            prefs = {p.key: p.value for p in (await session.execute(pref_stmt)).scalars().all()}
            
            # Recall recent relationship facts
            mem_stmt = select(PersistentMemory.fact).order_by(desc(PersistentMemory.learned_at)).limit(5)
            recent_facts = (await session.execute(mem_stmt)).scalars().all()
            
        style = prefs.get("response_style", "balanced")
        
        injection = (
            f"SYSTEM CONTEXT:\n"
            f"- Current Mode: {time_ctx['mode']} (Adjust tone accordingly)\n"
            f"- Preferred Response Style: {style}\n"
        )
        
        if recent_facts:
            injection += "- User Facts/Context:\n"
            for f in recent_facts:
                injection += f"  * {f}\n"
                
        # Limit to prevent prompt bloat
        return injection[:2000]
