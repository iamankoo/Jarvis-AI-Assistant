import asyncio
import psutil
import datetime
import logging
from typing import Callable, Awaitable, List

from jarvis.memory.adaptive_engine import AdaptiveEngine

logger = logging.getLogger(__name__)

class ProactiveEngine:
    def __init__(self, adaptive_engine: AdaptiveEngine, is_voice_active_cb: Callable[[], bool], suggestion_cb: Callable[[str], Awaitable[None]]):
        self.adaptive = adaptive_engine
        self.is_voice_active = is_voice_active_cb
        self.suggest = suggestion_cb
        
        self._cpu_high_start_time = None
        self._disabled_for_session = False
        
        self._last_routine_offer: dict[int, datetime.date] = {} # routine_id -> date
        self._last_activity_time = datetime.datetime.utcnow()
        
        self._tasks: List[asyncio.Task] = []

    def start(self):
        if not self._tasks:
            self._tasks.append(asyncio.create_task(self._monitor_battery()))
            self._tasks.append(asyncio.create_task(self._monitor_resources()))
            self._tasks.append(asyncio.create_task(self._monitor_routines()))
            self._tasks.append(asyncio.create_task(self._monitor_idle()))

    async def stop(self):
        for task in self._tasks:
            task.cancel()
        self._tasks.clear()

    def disable_for_session(self):
        self._disabled_for_session = True

    def register_activity(self):
        self._last_activity_time = datetime.datetime.utcnow()

    async def _try_suggest(self, message: str):
        if self._disabled_for_session:
            return
        if self.is_voice_active():
            return
        if not await self.adaptive.can_suggest():
            return
            
        await self.adaptive.log_suggestion(message)
        await self.suggest(message)

    async def _monitor_battery(self):
        while True:
            try:
                if not hasattr(psutil, "sensors_battery"):
                    break # Not supported on this OS
                batt = psutil.sensors_battery()
                if batt and not batt.power_plugged:
                    if batt.percent < 10:
                        await self._try_suggest("Your battery is critically low under 10 percent. Should I initiate a graceful shutdown to save your work?")
                    elif batt.percent < 20:
                        await self._try_suggest("Your battery is dropping below 20 percent. Want me to close background apps to save power?")
            except Exception as e:
                logger.error(f"Battery monitor error: {e}")
            await asyncio.sleep(60)

    async def _monitor_resources(self):
        while True:
            try:
                # CPU
                cpu = psutil.cpu_percent(interval=None)
                if cpu > 90:
                    if not self._cpu_high_start_time:
                        self._cpu_high_start_time = datetime.datetime.utcnow()
                    elif (datetime.datetime.utcnow() - self._cpu_high_start_time).total_seconds() > 30:
                        await self._try_suggest("Your CPU has been maxed out for a while. Want me to check what's causing it?")
                        self._cpu_high_start_time = None
                else:
                    self._cpu_high_start_time = None
                    
                # RAM
                mem = psutil.virtual_memory()
                if mem.percent > 85:
                    await self._try_suggest("Memory is running really high. Should I close some idle applications?")
                    
                # Disk
                disk = psutil.disk_usage('/')
                if disk.percent > 90:
                    await self._try_suggest("Your main storage is almost full. Want to see what's taking up the most space?")
                    
            except Exception as e:
                logger.error(f"Resource monitor error: {e}")
            await asyncio.sleep(60)

    async def _monitor_routines(self):
        while True:
            try:
                now = datetime.datetime.utcnow()
                hour = now.hour
                time_window_start = f"{hour:02d}:00"
                
                # Fetch routine for current hour window from DB
                from sqlalchemy import select
                from jarvis.memory.adaptive_models import Routine
                async with self.adaptive.async_session() as session:
                    stmt = select(Routine).where(Routine.time_window_start == time_window_start)
                    routines = (await session.execute(stmt)).scalars().all()
                    
                    for r in routines:
                        if r.confidence > 0.7:
                            last_offer_date = self._last_routine_offer.get(r.id)
                            if last_offer_date != now.date():
                                self._last_routine_offer[r.id] = now.date()
                                action = r.action_pattern[0].replace("_", " ")
                                target = r.action_pattern[1]
                                await self._try_suggest(f"It's about that time. Want me to {action} {target} for you?")
            except Exception as e:
                logger.error(f"Routine monitor error: {e}")
            await asyncio.sleep(60)

    async def _monitor_idle(self):
        while True:
            try:
                now = datetime.datetime.utcnow()
                hour = now.hour
                if 10 <= hour < 18:
                    delta = (now - self._last_activity_time).total_seconds()
                    if delta > 1200: # 20 mins
                        # Reset to avoid spam if user says no or ignores
                        self._last_activity_time = now
                        await self._try_suggest("You've been quiet for a bit. Want to pick up where you left off?")
            except Exception as e:
                logger.error(f"Idle monitor error: {e}")
            await asyncio.sleep(60)
