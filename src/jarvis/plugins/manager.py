from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PluginManifest:
    id: str
    name: str
    version: str
    capabilities: list[str]
    entrypoint: str | None = None
    description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "capabilities": self.capabilities,
            "entrypoint": self.entrypoint,
            "description": self.description,
        }


class PluginManager:
    def __init__(self, plugin_dir: Path) -> None:
        self.plugin_dir = plugin_dir
        self.plugins: list[PluginManifest] = []

    def discover(self) -> list[PluginManifest]:
        manifests: list[PluginManifest] = []
        for path in self.plugin_dir.rglob("plugin.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            manifests.append(
                PluginManifest(
                    id=payload["id"],
                    name=payload["name"],
                    version=payload["version"],
                    capabilities=list(payload.get("capabilities", [])),
                    entrypoint=payload.get("entrypoint"),
                    description=payload.get("description"),
                )
            )
        self.plugins = manifests
        return manifests

    def snapshot(self) -> list[dict[str, Any]]:
        return [plugin.to_dict() for plugin in self.plugins]
