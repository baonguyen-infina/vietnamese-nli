"""Submits jobs to ``deploy/modal/app.py``."""
from __future__ import annotations

import json
import os
from collections.abc import Sequence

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
