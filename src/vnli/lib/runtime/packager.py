from __future__ import annotations

import zipfile
from pathlib import Path

from vnli.lib.io import AtomicWriter


class ProjectPackager:
    """Zips an explicit list of source paths; secrets, data and outputs are never included."""

    INCLUDED = ("src", "configs", "deploy", "notebooks", "tests", "docs", "pyproject.toml",
                "README.md", "Makefile", ".env.example", ".gitignore")
    EXCLUDED_PARTS = {"__pycache__", ".ipynb_checkpoints"}
    EXCLUDED_SUFFIXES = {".pyc", ".pt", ".env"}
    ARCHIVE_ROOT = "vietnamese-nli"

    def __init__(self, root: Path):
        self.root = Path(root)

    def files(self) -> list[Path]:
        found: list[Path] = []
        for name in self.INCLUDED:
            path = self.root / name
            candidates = path.rglob("*") if path.is_dir() else [path]
            found.extend(item for item in candidates if item.is_file() and self._allowed(item))
        return sorted(found)

    def _allowed(self, path: Path) -> bool:
        parts = path.relative_to(self.root).parts
        return (not path.is_symlink()
                and not any(p in self.EXCLUDED_PARTS or p.endswith(".egg-info") for p in parts)
                and path.suffix not in self.EXCLUDED_SUFFIXES and path.name != ".env")

    def pack(self, target: Path | None = None) -> Path:
        target = target or self.root / "dist" / f"{self.ARCHIVE_ROOT}.zip"

        def _write(path: Path) -> None:
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                for item in self.files():
                    archive.write(item, Path(self.ARCHIVE_ROOT) / item.relative_to(self.root))

        return AtomicWriter.write(target, _write)
