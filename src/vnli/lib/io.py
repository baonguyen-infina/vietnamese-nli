"""Crash-safe file writing."""
from __future__ import annotations

import csv
import json
import os
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any


class AtomicWriter:
    """Writes to a temporary sibling, then renames, so readers never see a partial file."""

    @staticmethod
    def write(path: Path, writer: Callable[[Path], None]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
        try:
            writer(temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    @classmethod
    def text(cls, path: Path, content: str) -> Path:
        return cls.write(path, lambda p: p.write_text(content, encoding="utf-8"))

    @classmethod
    def json(cls, path: Path, payload: Any) -> Path:
        return cls.text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    @classmethod
    def csv(cls, path: Path, rows: Iterable[Mapping[str, Any]]) -> Path:
        rows = list(rows)
        if not rows:
            raise ValueError(f"Refusing to write an empty table to {path}")

        def _write(target: Path) -> None:
            with target.open("w", newline="", encoding="utf-8") as handle:
                table = csv.DictWriter(handle, fieldnames=list(rows[0]))
                table.writeheader()
                table.writerows(rows)

        return cls.write(path, _write)
