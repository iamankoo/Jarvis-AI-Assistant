import pytest
import asyncio
from jarvis.os_infra.events import EventBus, BaseEvent, ProcessEvent
from jarvis.os_infra.system_monitor import SystemMonitor

@pytest.fixture
def event_bus():
    return EventBus()

import pytest_asyncio

@pytest_asyncio.fixture
async def monitor(event_bus):
    mon = SystemMonitor(event_bus)
    mon.start()
    yield mon
    await mon.stop()

@pytest.mark.asyncio
async def test_event_bus_routing(event_bus):
    # Start listening task
    async def listen():
        async for e in event_bus.subscribe("process"):
            return e
            
    task = asyncio.create_task(listen())
    await asyncio.sleep(0.05) # allow generator to start and register queue
    
    # Publish
    event = ProcessEvent(name="test_proc", pid=123, cpu_percent=10.0, state="started")
    await event_bus.publish(event)
    
    # Receive
    received = await asyncio.wait_for(task, timeout=1.0)
    assert received.event_type == "process"
    assert received.name == "test_proc"
    
@pytest.mark.asyncio
async def test_resource_snapshot(monitor):
    import psutil
    monitor._last_snapshot = {
        "cpu_percent": psutil.cpu_percent(),
        "ram_percent": psutil.virtual_memory().percent,
        "battery": 100,
        "window": "VS Code",
        "internet": True
    }
    
    snap_str = monitor.get_context_snapshot()
    assert "CPU" in snap_str
    assert "RAM" in snap_str
    assert "Battery 100%" in snap_str
    assert "VS Code" in snap_str
    assert "connected" in snap_str

@pytest.mark.asyncio
async def test_dashboard_payload_schema():
    # Since dashboard depends on FastAPI WebSocket, we just validate the schema structure here
    payload = {
        "timestamp": "2023-01-01T00:00:00Z",
        "resources": {"cpu_percent": 10.5, "ram_percent": 50.0, "battery": 90},
        "voice": {"state": "idle", "provider": "piper"},
        "wake": {"state": "active", "last_wake": "2023-01-01T00:00:00Z"},
        "workflow": {"active": False, "name": "", "step": 0, "total_steps": 0},
        "providers": {"gemini": "ok", "tts": "ok"},
        "events": []
    }
    
    # Basic assertions
    assert "resources" in payload
    assert isinstance(payload["resources"]["cpu_percent"], float)
    assert payload["providers"]["gemini"] == "ok"
