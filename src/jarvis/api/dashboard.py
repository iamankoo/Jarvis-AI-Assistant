import asyncio
import datetime
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from typing import Dict, Any

from jarvis.os_infra.system_monitor import SystemMonitor
from jarvis.os_infra.events import EventBus

router = APIRouter()

class DashboardStreamer:
    def __init__(self, monitor: SystemMonitor, bus: EventBus):
        self.monitor = monitor
        self.bus = bus
        self._clients = set()
        self._loop_task = None

    def start(self):
        if not self._loop_task:
            self._loop_task = asyncio.create_task(self._broadcast_loop())

    async def stop(self):
        if self._loop_task:
            self._loop_task.cancel()
        for ws in self._clients:
            await ws.close()
        self._clients.clear()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self._clients.add(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self._clients:
            self._clients.remove(websocket)

    async def _broadcast_loop(self):
        # We will also pull events from the bus
        events_queue = []
        
        # Subscribe to all relevant events for the dashboard
        async def event_listener():
            async for event in self.bus.subscribe_many({"process", "window_focus", "connectivity", "file_change"}):
                events_queue.append({
                    "type": event.event_type,
                    "data": event.model_dump(),
                    "timestamp": event.timestamp.isoformat()
                })
                # Keep last 10 events
                if len(events_queue) > 10:
                    events_queue.pop(0)
                    
        asyncio.create_task(event_listener())
        
        while True:
            try:
                if self._clients:
                    snap = self.monitor._last_snapshot
                    payload = {
                        "timestamp": datetime.datetime.utcnow().isoformat(),
                        "resources": {
                            "cpu_percent": snap.get("cpu_percent", 0.0),
                            "ram_percent": snap.get("ram_percent", 0.0),
                            "battery": snap.get("battery", 100)
                        },
                        "voice": {
                            "state": "idle", # Hook to VoicePipeline in real integration
                            "provider": "piper"
                        },
                        "wake": {
                            "state": "active", # Hook to WakeEngine
                            "last_wake": datetime.datetime.utcnow().isoformat()
                        },
                        "workflow": {
                            "active": False,
                            "name": "",
                            "step": 0,
                            "total_steps": 0
                        },
                        "providers": {
                            "gemini": "ok" if snap.get("internet", False) else "error",
                            "tts": "ok" if snap.get("internet", False) else "error"
                        },
                        "events": list(events_queue)
                    }
                    
                    # Clear events queue after broadcasting so we don't repeat them infinitely
                    # Or keep them if frontend wants last 10. Let's just keep them for now.
                    
                    disconnected = []
                    for ws in self._clients:
                        try:
                            await ws.send_json(payload)
                        except WebSocketDisconnect:
                            disconnected.append(ws)
                        except Exception:
                            disconnected.append(ws)
                            
                    for ws in disconnected:
                        self.disconnect(ws)
                        
            except Exception as e:
                import logging
                logging.getLogger(__name__).error(f"Dashboard stream error: {e}")
                
            await asyncio.sleep(2)

# Global instances would be initialized in main.py, here we mock for the router
streamer: DashboardStreamer = None

@router.websocket("/ws/dashboard")
async def websocket_dashboard(websocket: WebSocket):
    if not streamer:
        await websocket.close(code=1011, reason="Streamer not initialized")
        return
        
    await streamer.connect(websocket)
    try:
        while True:
            # Keep connection open
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        streamer.disconnect(websocket)
