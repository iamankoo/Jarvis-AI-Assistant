from __future__ import annotations

import asyncio
from collections import deque

from jarvis.core.models import Event


class EventBus:
    def __init__(self, history_limit: int = 200) -> None:
        self._subscribers: list[asyncio.Queue[Event]] = []
        self._history: deque[Event] = deque(maxlen=history_limit)

    async def emit(self, event: Event) -> None:
        self._history.append(event)
        for queue in list(self._subscribers):
            await queue.put(event)

    def subscribe(self) -> asyncio.Queue[Event]:
        queue: asyncio.Queue[Event] = asyncio.Queue()
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[Event]) -> None:
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    def history(self, limit: int = 50) -> list[Event]:
        return list(self._history)[-limit:]
