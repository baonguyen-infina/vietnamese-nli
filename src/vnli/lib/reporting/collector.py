from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ResultCollector:
    """Reads completed runs. Smoke runs never reach a report."""

    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir)

    def collect(self, method: str | None = None) -> list[dict[str, Any]]:
        results = []
        for path in sorted(self.runs_dir.glob("*/result.json")):
            item = json.loads(path.read_text(encoding="utf-8"))
            if item["smoke"] or (method and item["method"] != method):
                continue
            latency = path.with_name("latency.json")
            if latency.exists():
                item["latency"] = json.loads(latency.read_text(encoding="utf-8"))
            results.append(item)
        return results
