import asyncio
import datetime
from typing import Dict, Any, AsyncGenerator, List, Set
from pydantic import BaseModel, Field

class BaseEvent(BaseModel):
    event_type: str
    timestamp: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)

class ProcessEvent(BaseEvent):
    event_type: str = "process"
    state: str # "started" or "stopped"
    name: str
    pid: int
    cpu_percent: float

class WindowFocusEvent(BaseEvent):
    event_type: str = "window_focus"
    app_name: str
    window_title: str

class FileChangeEvent(BaseEvent):
    event_type: str = "file_change"
    path: str
    action: str # "created", "modified", "deleted"

class ConnectivityEvent(BaseEvent):
    event_type: str = "connectivity"
    internet: bool
    provider_status: Dict[str, bool]

class EventBus:
    def __init__(self):
        self._subscribers: Dict[str, List[asyncio.Queue]] = {}
        
    async def publish(self, event: BaseEvent):
        if event.event_type in self._subscribers:
            for q in self._subscribers[event.event_type]:
                await q.put(event)
                
    async def subscribe(self, event_type: str) -> AsyncGenerator[BaseEvent, None]:
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        q = asyncio.Queue()
        self._subscribers[event_type].append(q)
        
        try:
            while True:
                event = await q.get()
                yield event
        finally:
            self._subscribers[event_type].remove(q)

    async def subscribe_many(self, event_types: Set[str]) -> AsyncGenerator[BaseEvent, None]:
        q = asyncio.Queue()
        for et in event_types:
            if et not in self._subscribers:
                self._subscribers[et] = []
            self._subscribers[et].append(q)
            
        try:
            while True:
                event = await q.get()
                yield event
        finally:
            for et in event_types:
                if q in self._subscribers.get(et, []):
                    self._subscribers[et].remove(q)
