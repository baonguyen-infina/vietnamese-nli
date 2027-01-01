"""Modal entry point. All logic stays in the ``vnli`` package.

Usage: ``vnli submit --runtime modal_h200 -- train --config ... --dataset vinli --seed 42``
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

REMOTE = "/root/vietnamese-nli"
STORAGE = "/vol"


class ModalSettings:
    """Values read on the submitting machine."""

    gpu = os.environ.get("VNLI_MODAL_GPU", "H200")
    max_containers = int(os.environ.get("VNLI_MODAL_MAX_CONTAINERS", "3"))
    smoke = os.environ.get("VNLI_MODAL_SMOKE") == "1"
    timeout = 30 * 60 if smoke else 24 * 60 * 60
    retries = 0 if smoke else 3

    @staticmethod
    def image() -> modal.Image:
        root = Path(__file__).resolve().parents[2] if modal.is_local() else Path(REMOTE)
        image = modal.Image.debian_slim(python_version="3.12")
        if modal.is_local():
            image = (image.pip_install_from_pyproject(
                        str(root / "pyproject.toml"),
                        optional_dependencies=["gpu", "tracking", "report"])
                     .env({"VNLI_HOME": REMOTE, "PYTHONPATH": f"{REMOTE}/src",
                           "VNLI_OUTPUT_DIR": f"{STORAGE}/outputs",
                           "VNLI_DATA_DIR": f"{STORAGE}/data", "HF_HOME": f"{STORAGE}/hf"})
                     .add_local_dir(root / "src", f"{REMOTE}/src",
                                    ignore=["**/__pycache__/**", "**/*.egg-info/**"])
                     .add_local_dir(root / "configs", f"{REMOTE}/configs"))
        return image


app = modal.App("vietnamese-nli")
volume = modal.Volume.from_name("vietnamese-nli", create_if_missing=True, version=2)


@app.function(image=ModalSettings.image(), gpu=ModalSettings.gpu, volumes={STORAGE: volume},
              secrets=[modal.Secret.from_name("vietnamese-nli")], timeout=ModalSettings.timeout,
              max_containers=ModalSettings.max_containers, cpu=8, memory=65536,
              retries=modal.Retries(max_retries=ModalSettings.retries, initial_delay=10.0))
def run_job(arguments: list[str]) -> str:
    """Run one CLI command. A preempted or retried job resumes from the volume."""
    try:
        subprocess.run([sys.executable, "-m", "vnli.cli.app", *arguments], check=True)
    finally:
        volume.commit()
    return " ".join(arguments)


@app.function(image=modal.Image.debian_slim(python_version="3.12"), timeout=24 * 60 * 60)
def launch(jobs: list[list[str]]) -> None:
    """Fan out on the server, so a detached submission survives a closed laptop."""
    failures = 0
    for job, outcome in zip(jobs, run_job.map(jobs, return_exceptions=True), strict=True):
        failed = isinstance(outcome, BaseException)
        failures += failed
        print("FAILED" if failed else "done", " ".join(job), outcome if failed else "")
    if failures:
        raise RuntimeError(f"{failures} of {len(jobs)} jobs failed")


@app.local_entrypoint()
def main(jobs: str) -> None:
    launch.remote(json.loads(jobs))
