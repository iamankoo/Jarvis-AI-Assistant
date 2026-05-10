from __future__ import annotations

import platform
import subprocess
import sys
import urllib.parse
import webbrowser
from pathlib import Path

from jarvis.automation.intents import HinglishIntentParser, IntentContext, ParsedIntent
from jarvis.config import JarvisSettings
from jarvis.core.models import AutomationAction


class DesktopAdapter:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root

    def open_url(self, url: str) -> str:
        webbrowser.open(url)
        return f"Opened {url}"

    def open_application(self, name: str) -> str:
        system = platform.system().lower()
        aliases = {
            "chrome": "chrome",
            "code": "code",
            "whatsapp": "https://web.whatsapp.com",
        }
        resolved = aliases.get(name, name)
        if resolved.startswith("http"):
            return self.open_url(resolved)
        if system == "windows":
            subprocess.Popen(resolved, shell=True)
        elif system == "darwin":
            subprocess.Popen(["open", "-a", resolved])
        else:
            subprocess.Popen([resolved])
        return f"Launched {name}"

    def open_folder(self, target: str) -> str:
        path = self._resolve_folder_target(target)
        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
        return f"Opened folder {path}"

    def open_project_in_vscode(self, project_name: str) -> str:
        project_path = self._find_project_path(project_name)
        if project_path is None:
            raise FileNotFoundError(f"Project '{project_name}' not found in {self.workspace_root}")
        subprocess.Popen(["code", str(project_path)])
        return f"Opened {project_path.name} in VS Code"

    def search_web(self, query: str) -> str:
        url = f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"
        return self.open_url(url)

    def set_system_volume(self, direction: str, steps: int) -> str:
        try:
            import pyautogui  # type: ignore
        except Exception as exc:
            raise RuntimeError("pyautogui is required for volume control") from exc

        key = "volumedown" if direction == "down" else "volumeup"
        for _ in range(max(1, steps)):
            pyautogui.press(key)
        return f"Adjusted volume {direction} by {max(1, steps)} step(s)"

    def toggle_media(self, action: str) -> str:
        try:
            import pyautogui  # type: ignore
        except Exception as exc:
            raise RuntimeError("pyautogui is required for media control") from exc

        key = "playpause"
        pyautogui.press(key)
        return f"Media {action}"

    def set_brightness(self, direction: str, steps: int) -> str:
        if sys.platform != "win32":
            raise RuntimeError("Brightness control is currently implemented for Windows only")
        delta = max(1, steps) * 10
        signed_delta = -delta if direction == "down" else delta
        command = (
            "$current=(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness; "
            f"$target=[Math]::Max(0,[Math]::Min(100,$current+({signed_delta}))); "
            "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods).WmiSetBrightness(1,$target)"
        )
        subprocess.check_output(["powershell", "-Command", command], text=True)
        return f"Adjusted brightness {direction}"

    def summarize_clipboard(self) -> str:
        if sys.platform == "win32":
            output = subprocess.check_output(["powershell", "-Command", "Get-Clipboard"], text=True)
            return output.strip()
        if sys.platform == "darwin":
            output = subprocess.check_output(["pbpaste"], text=True)
            return output.strip()
        output = subprocess.check_output(["xclip", "-selection", "clipboard", "-o"], text=True)
        return output.strip()

    def schedule_shutdown(self, minutes: int) -> str:
        if sys.platform != "win32":
            raise RuntimeError("Shutdown scheduling is currently implemented for Windows only")
        seconds = max(0, minutes) * 60
        subprocess.check_output(["shutdown", "/s", "/t", str(seconds)], text=True)
        return f"Scheduled shutdown in {minutes} minute(s)"

    def restart_system(self) -> str:
        if sys.platform != "win32":
            raise RuntimeError("Restart is currently implemented for Windows only")
        subprocess.check_output(["shutdown", "/r", "/t", "0"], text=True)
        return "Restarting system"

    def lock_screen(self) -> str:
        if sys.platform != "win32":
            raise RuntimeError("Lock screen is currently implemented for Windows only")
        subprocess.check_output(["rundll32.exe", "user32.dll,LockWorkStation"], text=True)
        return "Locked the screen"

    def _resolve_folder_target(self, target: str) -> Path:
        normalized = target.lower().strip()
        if normalized in {"downloads", "download"}:
            return Path.home() / "Downloads"
        if normalized in {"desktop"}:
            return Path.home() / "Desktop"
        candidate = Path(target)
        if candidate.is_absolute():
            return candidate
        if (self.workspace_root / target).exists():
            return self.workspace_root / target
        return Path.home()

    def _find_project_path(self, project_name: str) -> Path | None:
        target = project_name.lower().replace(" ", "").replace("-", "")
        for path in self.workspace_root.iterdir():
            if not path.is_dir():
                continue
            normalized = path.name.lower().replace(" ", "").replace("-", "")
            if target in normalized or normalized in target:
                return path
        return None


class AutomationEngine:
    def __init__(self, settings: JarvisSettings, adapter: DesktopAdapter | None = None) -> None:
        self.settings = settings
        self.adapter = adapter or DesktopAdapter(settings.workspace_root)
        self.parser = HinglishIntentParser(settings.workspace_root)
        self.context = IntentContext()

    def plan(self, text: str, *, execute: bool = False) -> list[AutomationAction]:
        intent = self.parser.parse(text, self.context)
        if intent is None:
            return []

        self.context = self.parser.update_context(self.context, intent)
        actions = self._actions_from_intent(intent, execute=execute)

        if execute and self.settings.allow_desktop_automation:
            self._execute(actions)
        elif execute and actions:
            for action in actions:
                if action.requires_confirmation:
                    action.status = "blocked"
                    action.result = "This action needs explicit confirmation before execution."
                else:
                    action.status = "blocked"
                    action.result = "Automation execution is disabled in settings."
                action.dry_run = True

        return actions

    def _actions_from_intent(self, intent: ParsedIntent, *, execute: bool) -> list[AutomationAction]:
        dry_run = not execute
        slots = intent.slots
        if intent.name == "open_application":
            return [AutomationAction(name="open_application", parameters=slots, dry_run=dry_run)]
        if intent.name == "open_url":
            return [AutomationAction(name="open_url", parameters=slots, dry_run=dry_run)]
        if intent.name == "search_web":
            return [AutomationAction(name="search_web", parameters=slots, dry_run=dry_run)]
        if intent.name == "open_folder":
            return [AutomationAction(name="open_folder", parameters=slots, dry_run=dry_run)]
        if intent.name == "continue_project":
            return [
                AutomationAction(name="open_application", parameters={"name": "code"}, dry_run=dry_run),
                AutomationAction(name="open_project_in_vscode", parameters=slots, dry_run=dry_run),
            ]
        if intent.name == "set_volume":
            return [AutomationAction(name="set_volume", parameters=slots, dry_run=dry_run)]
        if intent.name == "set_brightness":
            return [AutomationAction(name="set_brightness", parameters=slots, dry_run=dry_run)]
        if intent.name in {"media_pause", "play_music"}:
            return [AutomationAction(name="toggle_media", parameters={"action": intent.name}, dry_run=dry_run)]
        if intent.name == "run_workflow":
            return [AutomationAction(name="run_workflow", parameters=slots, dry_run=True, status="planned")]
        if intent.name == "send_message":
            return [
                AutomationAction(
                    name="send_message",
                    parameters=slots,
                    dry_run=True,
                    requires_confirmation=True,
                    status="planned",
                    result="Prepared message workflow. Confirmation and platform integration are required before sending.",
                )
            ]
        if intent.name == "reply_message":
            return [
                AutomationAction(
                    name="reply_message",
                    parameters=slots,
                    dry_run=True,
                    requires_confirmation=True,
                    status="planned",
                    result="Prepared reply workflow. Confirmation is required before sending.",
                )
            ]
        if intent.name == "shutdown_system":
            return [
                AutomationAction(
                    name="shutdown_system",
                    parameters=slots,
                    dry_run=True,
                    requires_confirmation=True,
                    status="planned",
                    result="Shutdown is high-risk and requires explicit confirmation.",
                )
            ]
        if intent.name == "restart_system":
            return [
                AutomationAction(
                    name="restart_system",
                    parameters=slots,
                    dry_run=True,
                    requires_confirmation=True,
                    status="planned",
                    result="Restart is high-risk and requires explicit confirmation.",
                )
            ]
        if intent.name == "lock_screen":
            return [
                AutomationAction(
                    name="lock_screen",
                    parameters=slots,
                    dry_run=True,
                    requires_confirmation=True,
                    status="planned",
                    result="Lock screen is protected and requires explicit confirmation.",
                )
            ]
        if intent.name == "interrupt_speech":
            return [AutomationAction(name="interrupt_speech", parameters={}, dry_run=False, status="executed", result="Stopping speech.")]
        return []

    def _execute(self, actions: list[AutomationAction]) -> None:
        for action in actions:
            try:
                if action.requires_confirmation:
                    action.status = "blocked"
                    action.result = "This action needs explicit confirmation before execution."
                    continue

                if action.name == "open_application":
                    action.result = self.adapter.open_application(action.parameters["name"])
                elif action.name == "open_url":
                    action.result = self.adapter.open_url(action.parameters["url"])
                elif action.name == "search_web":
                    action.result = self.adapter.search_web(action.parameters["query"])
                elif action.name == "open_folder":
                    action.result = self.adapter.open_folder(action.parameters["target"])
                elif action.name == "open_project_in_vscode":
                    action.result = self.adapter.open_project_in_vscode(action.parameters["project"])
                elif action.name == "set_volume":
                    action.result = self.adapter.set_system_volume(action.parameters["direction"], action.parameters.get("steps", 1))
                elif action.name == "set_brightness":
                    action.result = self.adapter.set_brightness(action.parameters["direction"], action.parameters.get("steps", 1))
                elif action.name == "toggle_media":
                    action.result = self.adapter.toggle_media(action.parameters["action"])
                elif action.name == "run_workflow":
                    action.result = "Workflow planning is ready. Execution adapters should be attached at workflow level."
                elif action.name == "shutdown_system":
                    action.result = self.adapter.schedule_shutdown(action.parameters.get("minutes", 0))
                elif action.name == "restart_system":
                    action.result = self.adapter.restart_system()
                elif action.name == "lock_screen":
                    action.result = self.adapter.lock_screen()
                elif action.name == "interrupt_speech":
                    action.result = "Speech interrupted."
                action.status = "executed"
                action.dry_run = False
            except Exception as exc:
                action.status = "failed"
                action.result = str(exc)
