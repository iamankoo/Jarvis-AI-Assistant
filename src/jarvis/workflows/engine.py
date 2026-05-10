from __future__ import annotations

from pathlib import Path
from typing import Any


class WorkflowEngine:
    def __init__(self, workspace_root: Path | None = None) -> None:
        self.workspace_root = workspace_root or Path(__file__).resolve().parents[4]

    def suggest(self, text: str) -> dict[str, Any] | None:
        lowered = text.lower()
        if "prepare my day" in lowered:
            return {
                "name": "prepare_day",
                "steps": [
                    "Collect calendar events",
                    "Review top priorities",
                    "Assemble focus blocks",
                    "Highlight likely blockers",
                ],
            }
        if "research" in lowered:
            return {
                "name": "research_brief",
                "steps": [
                    "Clarify objective",
                    "Gather trusted sources",
                    "Summarize insights",
                    "Recommend next actions",
                ],
            }
        if "continue indo pay" in lowered or "indo pay continue" in lowered:
            return {
                "name": "continue_project",
                "steps": [
                    "Open VS Code",
                    "Open the Indo Pay project workspace",
                    "Restore the latest working context",
                    "Summarize last known progress",
                ],
                "project": self._resolve_project("indo-pay"),
            }
        if "study environment" in lowered or "focus mode" in lowered:
            return {
                "name": "prepare_study_environment",
                "steps": [
                    "Open study workspace",
                    "Prepare focus-friendly apps",
                    "Reduce distractions",
                    "Bring notes and tasks to the foreground",
                ],
            }
        return None

    def _resolve_project(self, project_name: str) -> str | None:
        normalized_query = project_name.lower().replace(" ", "").replace("-", "")
        for path in self.workspace_root.iterdir():
            if not path.is_dir():
                continue
            normalized = path.name.lower().replace(" ", "").replace("-", "")
            if normalized_query in normalized or normalized in normalized_query:
                return str(path)
        return None
