from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.plugins.manager import PluginManager


class PluginManagerTests(unittest.TestCase):
    def test_discovers_plugin_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            plugin_dir = Path(temp_dir) / "plugins" / "sample"
            plugin_dir.mkdir(parents=True)
            manifest_path = plugin_dir / "plugin.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "id": "sample",
                        "name": "Sample",
                        "version": "0.0.1",
                        "capabilities": ["demo.capability"],
                    }
                ),
                encoding="utf-8",
            )

            manager = PluginManager(Path(temp_dir) / "plugins")
            manifests = manager.discover()
            self.assertEqual(len(manifests), 1)
            self.assertEqual(manifests[0].id, "sample")


if __name__ == "__main__":
    unittest.main()
