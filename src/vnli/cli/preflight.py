"""Rehearses the whole life of a run, so a long training cannot fail at the end."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from vnli.cli.base import BaseCommand
from vnli.lib.config import ConfigLoader


class PreflightCommand(BaseCommand):
    """Every stage is a new process, as it is after a crash or on another machine."""

    name = "preflight"
    help = "rehearse train, crash, resume, upload, reload and analysis on 48 examples"
    TOLERANCE = 1e-6
    ARTIFACTS = ("manifest.json", "result.json", "best.pt", "train_history.csv",
                 "dev_history.csv", "dev_predictions.csv", "dev_samples.csv",
                 "test_predictions.csv", "test_samples.csv", "latency.json",
                 "analysis_errors.json")

    def configure(self, parser):
        parser.add_argument("--config", required=True)
        parser.add_argument("--dataset", default="vinli")
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                            dest="overrides")

    def execute(self, args):
        loader = ConfigLoader(self.paths)
        real = loader.load(args.config, args.dataset, args.seed, overrides=args.overrides)
        # Smoke mode disables both services; full-length padding gives the peak memory.
        overrides = ["training.padding=max_length", f"tracking.backend={real.tracking.backend}",
                     f"storage.backend={real.storage.backend}", *args.overrides]
        config = loader.load(args.config, args.dataset, args.seed, smoke=True,
                             overrides=overrides)
        train = ["train", "--config", args.config, "--dataset", args.dataset, "--seed",
                 str(args.seed), "--smoke", *(p for o in overrides for p in ("--set", o))]
        run_id, run_dir = config.run_id, self.paths.run(config.run_id)

        self._crash([*train, "--restart"], run_dir / "resume.pt")
        self._stage("resume after a crash", train, expect="Resumed at step")
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        expected = result["test"]["macro_f1"]
        if config.storage.backend != "none" and not (run_dir / "stored_at.txt").exists():
            raise RuntimeError("Preflight failed at: upload (see UPLOAD FAILED above)")
        names = list(self.ARTIFACTS)
        if config.model.get("decoder") or config.method == "grip":
            names += ["dev_representations.npz", "test_representations.npz"]
        missing = [name for name in names if not (run_dir / name).exists()]
        if missing:
            raise RuntimeError(f"Preflight failed at: result files, missing {missing}")
        print("PREFLIGHT OK: result files", flush=True)
        self._check_reload("reload the checkpoint", run_id, expected)
        self._stage("number formats (BF16, FP32, NF4)", ["audit", "--run-id", run_id])
        self._stage("latency", ["benchmark", "--run-id", run_id, "--repeats", "1"])
        self._stage("error analysis", ["analyze", "--run-id", run_id])
        readout = config.model.get("readout", {})
        if readout.get("type") == "grip" and readout.get("gated", True):
            self._stage("gate analysis", ["analyze", "--run-id", run_id, "--kind", "gate"])
        if config.storage.backend == "huggingface":
            with tempfile.TemporaryDirectory() as folder:
                elsewhere = {"VNLI_OUTPUT_DIR": folder}
                self._stage("download from Hugging Face", ["pull", "--run-id", run_id],
                            environment=elsewhere)
                self._check_reload("use the downloaded checkpoint", run_id, expected, elsewhere)
        print(f"PREFLIGHT PASSED {run_id}: peak memory {result['peak_memory_gib']:.1f} GiB, "
              f"{result['train_seconds']:.0f} s training on {result['device']}", flush=True)
        return 0

    @staticmethod
    def _command(arguments: list[str]) -> list[str]:
        return [sys.executable, "-m", "vnli.cli.app", *arguments]

    def _crash(self, arguments: list[str], resume: Path) -> None:
        """Kill training as soon as it has written a resume checkpoint."""
        started = time.time()
        process = subprocess.Popen(self._command(arguments))
        while process.poll() is None:
            if resume.exists() and resume.stat().st_mtime >= started:
                process.kill()
                process.wait()
                print("PREFLIGHT OK: training killed after a resume checkpoint", flush=True)
                return
            time.sleep(0.02)
        raise RuntimeError(f"Training ended (exit {process.returncode}) before it was killed")

    def _stage(self, title: str, arguments: list[str], expect: str = "",
               environment: dict[str, str] | None = None) -> str:
        process = subprocess.run(self._command(arguments), text=True, stdout=subprocess.PIPE,
                                 env={**os.environ, **(environment or {})})
        print(process.stdout, flush=True)
        if process.returncode or expect not in process.stdout:
            raise RuntimeError(f"Preflight failed at: {title}")
        print(f"PREFLIGHT OK: {title}", flush=True)
        return process.stdout

    def _check_reload(self, title: str, run_id: str, expected: float,
                      environment: dict[str, str] | None = None) -> None:
        output = self._stage(title, ["evaluate", "--run-id", run_id], environment=environment)
        score = json.loads(output[output.index("{"):])["macro_f1"]
        if abs(score - expected) > self.TOLERANCE:
            raise RuntimeError(f"{title}: Macro-F1 {score} differs from {expected}")
