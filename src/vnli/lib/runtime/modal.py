"""Submits jobs to ``deploy/modal/app.py``."""
from __future__ import annotations

import json
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from vnli.lib.io import AtomicWriter
from vnli.lib.runtime.base import BaseRuntime


class ModalRuntime(BaseRuntime):
    """Each job gets its own GPU container; outputs live in a persistent volume."""

    def submit(self, jobs: Sequence[Sequence[str]]) -> None:
        environment = {**os.environ, "VNLI_MODAL_GPU": str(self.options["gpu"]),
                       "VNLI_MODAL_MAX_CONTAINERS": str(self.options["max_containers"])}
        if all("--smoke" in job or job[0] == "preflight" for job in jobs):
            environment["VNLI_MODAL_SMOKE"] = "1"  # short limit, no paid retries
        command = ["modal", "run"]
        if self.options.get("detach", True):
            command.append("--detach")
        command += [str(self.paths.root / "deploy" / "modal" / "app.py"),
                    "--jobs", json.dumps([list(job) for job in jobs])]
        self.executor.run(command, env=environment)


class ModalVolumeReader:
    """Copies results from the volume to this machine, leaving checkpoints there."""

    VOLUME = "vietnamese-nli"
    WORKERS = 16

    def __init__(self, outputs: Path, volume=None):
        import modal

        self.outputs = outputs
        self.volume = volume or modal.Volume.from_name(self.VOLUME)

    def fetch(self, *, checkpoints: bool = False) -> list[Path]:
        """Download new or changed files in parallel; return the files that were copied."""
        entries = [entry for entry in self.volume.listdir("outputs", recursive=True)
                   if self._wanted(entry, checkpoints)]
        with ThreadPoolExecutor(self.WORKERS) as pool:
            return [path for path in pool.map(self._copy, entries) if path]

    @staticmethod
    def _wanted(entry, checkpoints: bool) -> bool:
        path = PurePosixPath(entry.path)
        hidden = path.name.startswith(".") or path.name == "resume.pt"
        return (entry.type.name == "FILE" and not hidden and ".." not in path.parts
                and (path.suffix != ".pt" or checkpoints))

    def _copy(self, entry) -> Path | None:
        target = self.outputs / PurePosixPath(entry.path).relative_to("outputs")
        if target.exists():
            local = target.stat()
            if local.st_size == entry.size and local.st_mtime >= entry.mtime:
                return None

        def _write(temporary: Path) -> None:
            with temporary.open("wb") as handle:
                for chunk in self.volume.read_file(entry.path):
                    handle.write(chunk)

        return AtomicWriter.write(target, _write)
