"""Submits jobs to ``deploy/modal/app.py``."""
from __future__ import annotations

import json
import os
from collections.abc import Sequence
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

    def __init__(self, outputs: Path, volume=None):
        import modal

        self.outputs = outputs
        self.volume = volume or modal.Volume.from_name(self.VOLUME)

    def fetch(self, *, checkpoints: bool = False) -> list[Path]:
        saved = []
        for entry in self.volume.listdir("outputs", recursive=True):
            path = PurePosixPath(entry.path)
            hidden = path.name.startswith(".") or path.name == "resume.pt"
            if (entry.type.name != "FILE" or hidden or ".." in path.parts
                    or (path.suffix == ".pt" and not checkpoints)):
                continue
            target = self.outputs / path.relative_to("outputs")

            def _write(temporary: Path, source: str = entry.path) -> None:
                with temporary.open("wb") as handle:
                    for chunk in self.volume.read_file(source):
                        handle.write(chunk)

            saved.append(AtomicWriter.write(target, _write))
        return saved
