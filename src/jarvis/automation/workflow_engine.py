import asyncio
import logging
from typing import Callable, Awaitable, List
from jarvis.automation.desktop_agent import DesktopAgent
from jarvis.automation.browser_agent import BrowserAgent

logger = logging.getLogger(__name__)

class WorkflowStep:
    def __init__(self, name: str, action: Callable[..., Awaitable[str]], *args, **kwargs):
        self.name = name
        self.action = action
        self.args = args
        self.kwargs = kwargs

class WorkflowEngine:
    def __init__(self, tts_callback: Callable[[str], Awaitable[None]]):
        self.tts = tts_callback
        self.desktop = DesktopAgent()
        self.browser = BrowserAgent()
        
        self._is_paused = False
        self._is_cancelled = False
        self._current_task: asyncio.Task | None = None

    async def execute_workflow(self, steps: List[WorkflowStep]):
        self._is_paused = False
        self._is_cancelled = False
        
        for step in steps:
            while self._is_paused and not self._is_cancelled:
                await asyncio.sleep(0.5)
                
            if self._is_cancelled:
                await self.tts("Workflow cancelled.")
                break
                
            try:
                # Narrate step start
                # await self.tts(f"Starting step: {step.name}")
                result = await step.action(*step.args, **step.kwargs)
                await self.tts(f"Completed {step.name}. {result}")
            except Exception as e:
                logger.error(f"Workflow step {step.name} failed: {e}")
                await self.tts(f"Step {step.name} failed. Attempting recovery or skipping.")
                # Basic recovery/skip strategy
                continue

    def pause(self):
        self._is_paused = True

    def resume(self):
        self._is_paused = False

    def cancel(self):
        self._is_cancelled = True

    # BUILT-IN WORKFLOWS
    async def run_dev_session(self):
        steps = [
            WorkflowStep("Open VS Code", self.desktop.open_app, "vscode"),
            WorkflowStep("Open Terminal", self.desktop.open_app, "terminal"),
            WorkflowStep("Open Browser", self.browser.start_browser, headless=False)
        ]
        await self.execute_workflow(steps)

    async def run_music_and_focus(self):
        steps = [
            WorkflowStep("Open Spotify", self.desktop.open_app, "spotify"),
            WorkflowStep("Set Volume", self.desktop.set_volume, 50),
            # Play pause triggers playback if Spotify remembers last state
            WorkflowStep("Play Music", self.desktop.play_pause) 
        ]
        await self.execute_workflow(steps)

    async def run_morning_routine(self):
        await self.tts("Good morning. Initializing your desktop.")
        steps = [
            WorkflowStep("Open Email", self.browser.open_url, "https://mail.google.com"),
            WorkflowStep("Open Calendar", self.desktop.open_app, "calendar"),
            WorkflowStep("Open Slack", self.desktop.open_app, "slack")
        ]
        await self.execute_workflow(steps)

    async def run_send_report(self, to: str, body: str):
        steps = [
            WorkflowStep("Draft Report", self.browser.compose_email, to=to, subject="Daily Report", body=body)
        ]
        await self.execute_workflow(steps)
