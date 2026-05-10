import asyncio
import time
import json
import logging
from typing import Callable, Awaitable, Dict, Any, Optional

from jarvis.automation.workflow_models import WorkflowPlan, WorkflowStep, WorkflowResult
from jarvis.automation.desktop_agent import DesktopAgent
from jarvis.automation.browser_agent import BrowserAgent

logger = logging.getLogger(__name__)

class WorkflowPlanner:
    def __init__(self):
        self.desktop = DesktopAgent()
        self.browser = BrowserAgent()
        self._is_paused = False
        self._is_cancelled = False
        
    async def plan(self, user_request: str, context: Dict[str, Any]) -> WorkflowPlan:
        """
        Uses an LLM (mocked here for specific built-in templates) to decompose natural language into a WorkflowPlan.
        In a full implementation, this sends the prompt to the Orchestrator/Gemini.
        """
        req_lower = user_request.lower()
        steps = []
        name = "Custom Workflow"
        
        # BUILT-IN WORKFLOW TEMPLATES
        if "open project" in req_lower:
            name = "Open Project"
            project_name = user_request.lower().replace("open project", "").strip()
            steps = [
                WorkflowStep(action="open_folder", params={"path": f"~\\Documents\\{project_name}"}),
                WorkflowStep(action="open_app", params={"app_name": "vscode"}),
                WorkflowStep(action="open_app", params={"app_name": "terminal"}),
                WorkflowStep(action="ask_user", params={"question": "Should I also open the browser?"}, requires_confirm=True)
            ]
        elif "play" in req_lower:
            name = "Play Music"
            query = user_request.lower().replace("play", "").strip()
            steps = [
                WorkflowStep(action="open_youtube", params={"query": query}),
                WorkflowStep(action="set_volume", params={"level": 50})
            ]
        elif "email" in req_lower and "send" in req_lower:
            name = "Write and Send Email"
            # Extractor logic (simplified)
            steps = [
                WorkflowStep(action="draft_email", params={"to": "recipient@example.com", "subject": "Draft", "body": "LLM drafted body..."}),
                WorkflowStep(action="read_draft", params={}),
                WorkflowStep(action="confirm_send", params={}, requires_confirm=True),
                WorkflowStep(action="send_email", params={})
            ]
        elif "research" in req_lower:
            name = "Research Topic"
            topic = user_request.lower().replace("research", "").strip()
            steps = [
                WorkflowStep(action="google_search", params={"query": topic}),
                WorkflowStep(action="summarize_results", params={}),
                WorkflowStep(action="ask_user", params={"question": "Want me to open any of these?"}, requires_confirm=True)
            ]
        elif "morning setup" in req_lower:
            name = "Morning Setup"
            steps = [
                WorkflowStep(action="greet", params={"context": "time_and_weather"}),
                WorkflowStep(action="open_app", params={"app_name": "chrome"}),
                WorkflowStep(action="open_app", params={"app_name": "slack"}),
                WorkflowStep(action="system_status", params={})
            ]
        else:
            # Fallback JSON parsing simulation
            name = "General Task"
            steps = [WorkflowStep(action="general_task", params={"task": user_request})]
            
        return WorkflowPlan(name=name, steps=steps)

    async def execute(self, plan: WorkflowPlan, step_callback: Callable[[str], Awaitable[None]]) -> WorkflowResult:
        self._is_paused = False
        self._is_cancelled = False
        plan.status = "running"
        
        completed_steps = 0
        failed_step = None
        start_time = time.time()
        
        for step in plan.steps:
            while self._is_paused and not self._is_cancelled:
                await asyncio.sleep(0.5)
                
            if self._is_cancelled:
                plan.status = "cancelled"
                break
                
            step.status = "running"
            
            if step.requires_confirm:
                await step_callback(f"Confirmation required: {step.params.get('question', 'Proceed with next step?')}")
                # Mock wait for confirm
                await asyncio.sleep(1)
            
            try:
                # Dispatch action
                result = await self._dispatch_action(step.action, step.params)
                step.status = "completed"
                step.result = result
                completed_steps += 1
                await step_callback(f"Completed {step.action}. {result}")
            except Exception as e:
                logger.error(f"Step {step.action} failed: {e}")
                step.status = "failed"
                step.error = str(e)
                failed_step = step.action
                plan.status = "failed"
                await step_callback(f"Step {step.action} failed: {str(e)}")
                break
                
        if plan.status == "running":
            plan.status = "completed"
            
        return WorkflowResult(
            plan_id=plan.id,
            success=plan.status == "completed",
            completed_steps=completed_steps,
            failed_step=failed_step,
            duration=time.time() - start_time
        )

    async def _dispatch_action(self, action: str, params: dict) -> str:
        if action == "open_folder": return await self.desktop.open_folder(params.get("path", ""))
        elif action == "open_app": return await self.desktop.open_app(params.get("app_name", ""))
        elif action == "open_youtube": return await self.browser.open_youtube(params.get("query", ""))
        elif action == "set_volume": return await self.desktop.set_volume(params.get("level", 50))
        elif action == "google_search": 
            res = await self.browser.google_search(params.get("query", ""))
            return f"Found {len(res)} results."
        elif action in ["draft_email", "read_draft", "confirm_send", "send_email", "summarize_results", "greet", "system_status", "ask_user", "general_task"]:
            # Mock complex integrations for now
            await asyncio.sleep(0.5)
            return "Done."
        else:
            raise ValueError(f"Unknown action: {action}")

    def pause(self):
        self._is_paused = True

    def resume(self):
        self._is_paused = False

    def cancel(self):
        self._is_cancelled = True
