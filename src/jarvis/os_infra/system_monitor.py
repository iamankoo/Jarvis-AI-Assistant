import asyncio
import psutil
import platform
import subprocess
import httpx
import logging
import os
from typing import Dict, Any, List

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from jarvis.os_infra.events import EventBus, ProcessEvent, WindowFocusEvent, FileChangeEvent, ConnectivityEvent

logger = logging.getLogger(__name__)

class FileMonitorHandler(FileSystemEventHandler):
    def __init__(self, bus: EventBus):
        self.bus = bus
        self.loop = asyncio.get_event_loop()

    def _emit(self, path: str, event_type: str):
        # Fire and forget into asyncio event loop
        asyncio.run_coroutine_threadsafe(
            self.bus.publish(FileChangeEvent(path=path, action=event_type)),
            self.loop
        )

    def on_created(self, event): self._emit(event.src_path, "created")
    def on_modified(self, event): self._emit(event.src_path, "modified")
    def on_deleted(self, event): self._emit(event.src_path, "deleted")

class SystemMonitor:
    def __init__(self, bus: EventBus):
        self.bus = bus
        self._tasks: List[asyncio.Task] = []
        self._last_snapshot: Dict[str, Any] = {}
        
        # State tracking for delta events
        self._last_processes: set[int] = set()
        self._last_window: str = ""
        
        self.observer = None

    def start(self):
        self._tasks.append(asyncio.create_task(self._monitor_resources()))
        self._tasks.append(asyncio.create_task(self._monitor_processes()))
        self._tasks.append(asyncio.create_task(self._monitor_window()))
        self._tasks.append(asyncio.create_task(self._monitor_connectivity()))

    async def stop(self):
        for t in self._tasks:
            t.cancel()
        self._tasks.clear()
        if self.observer:
            self.observer.stop()
            self.observer.join()

    def start_file_monitor(self, paths: List[str]):
        if not self.observer:
            self.observer = Observer()
            handler = FileMonitorHandler(self.bus)
            for path in paths:
                if os.path.exists(path):
                    self.observer.schedule(handler, path, recursive=True)
            self.observer.start()

    async def _monitor_resources(self):
        while True:
            try:
                cpu_percent = psutil.cpu_percent(interval=None)
                mem = psutil.virtual_memory()
                
                battery_percent = 100
                if hasattr(psutil, "sensors_battery"):
                    batt = psutil.sensors_battery()
                    if batt: battery_percent = batt.percent
                    
                self._last_snapshot = {
                    "cpu_percent": cpu_percent,
                    "ram_percent": mem.percent,
                    "battery": battery_percent,
                    "window": self._last_window,
                    "internet": self._last_snapshot.get("internet", False)
                }
            except Exception as e:
                logger.error(f"Resource monitor err: {e}")
            await asyncio.sleep(5)

    async def _monitor_processes(self):
        while True:
            try:
                current_procs = set()
                for proc in psutil.process_iter(['pid', 'name', 'cpu_percent']):
                    try:
                        cpu = proc.info['cpu_percent'] or 0.0
                        if cpu > 5.0:
                            pid = proc.info['pid']
                            name = proc.info['name']
                            current_procs.add(pid)
                            if pid not in self._last_processes:
                                await self.bus.publish(ProcessEvent(state="started", name=name, pid=pid, cpu_percent=cpu))
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                
                # Detect died processes
                died = self._last_processes - current_procs
                for pid in died:
                    await self.bus.publish(ProcessEvent(state="stopped", name="unknown", pid=pid, cpu_percent=0.0))
                    
                self._last_processes = current_procs
            except Exception as e:
                logger.error(f"Process monitor err: {e}")
            await asyncio.sleep(10)

    def _get_active_window(self) -> tuple[str, str]:
        os_name = platform.system()
        try:
            if os_name == "Windows":
                import win32gui
                import win32process
                window = win32gui.GetForegroundWindow()
                title = win32gui.GetWindowText(window)
                _, pid = win32process.GetWindowThreadProcessId(window)
                app_name = psutil.Process(pid).name() if pid > 0 else "Unknown"
                return app_name, title
            elif os_name == "Linux":
                title = subprocess.check_output(["xdotool", "getactivewindow", "getwindowname"]).decode().strip()
                return "LinuxApp", title
            elif os_name == "Darwin":
                app_name = subprocess.check_output(["osascript", "-e", 'tell application "System Events" to get name of first process whose frontmost is true']).decode().strip()
                return app_name, app_name
        except Exception:
            pass
        return "Unknown", "Unknown"

    async def _monitor_window(self):
        while True:
            try:
                app_name, title = self._get_active_window()
                window_str = f"{app_name}: {title}"
                if window_str != self._last_window and title != "Unknown":
                    self._last_window = window_str
                    self._last_snapshot["window"] = app_name
                    await self.bus.publish(WindowFocusEvent(app_name=app_name, window_title=title))
            except Exception as e:
                logger.error(f"Window monitor err: {e}")
            await asyncio.sleep(2)

    async def _monitor_connectivity(self):
        while True:
            try:
                internet = False
                os_name = platform.system()
                param = '-n' if os_name == 'Windows' else '-c'
                command = ['ping', param, '1', '8.8.8.8']
                
                if subprocess.call(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
                    internet = True
                    
                # In real scenario, test Gemini via httpx
                gemini_ok = internet
                tts_ok = internet
                
                self._last_snapshot["internet"] = internet
                
                await self.bus.publish(ConnectivityEvent(
                    internet=internet,
                    provider_status={"gemini": gemini_ok, "tts": tts_ok}
                ))
            except Exception as e:
                logger.error(f"Connectivity monitor err: {e}")
            await asyncio.sleep(30)

    def get_context_snapshot(self) -> str:
        """Returns max 80 token string for orchestration context."""
        snap = self._last_snapshot
        cpu = snap.get("cpu_percent", 0.0)
        ram = snap.get("ram_percent", 0.0)
        batt = snap.get("battery", 100)
        window = snap.get("window", "Unknown")
        net = "connected" if snap.get("internet", False) else "disconnected"
        
        return f"CPU {cpu}%, RAM {ram}%, Battery {batt}%. Active: {window}. Internet: {net}."
