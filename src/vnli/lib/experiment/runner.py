"""Runs one experiment from configuration to stored result."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch

from vnli.lib.config import ConfigLoader, ExperimentConfig
from vnli.lib.data import DataFingerprint, DatasetFactory, NLIExample
from vnli.lib.evaluation import ErrorAnalyzer, Evaluator, MetricCalculator, PredictionWriter
from vnli.lib.evaluation.analysis import AnalysisContext
from vnli.lib.experiment.manifest import RunManifest
from vnli.lib.io import AtomicWriter
from vnli.lib.modeling import BaseMethod, MethodRegistry
from vnli.lib.paths import ProjectPaths
from vnli.lib.profiling import GPUMonitor, LatencyBenchmark, ParameterCounter
from vnli.lib.storage import HuggingFaceStore, StoreFactory
from vnli.lib.tracking import TrackerFactory
from vnli.lib.training import CheckpointManager
from vnli.lib.training.callbacks import TrackingCallback
from vnli.lib.training.seeding import RandomState


class ExperimentRunner:
    """Facade used by every command, notebook and remote runtime."""

    RESULT = "result.json"
    STORED = "stored_at.txt"

    def __init__(self, paths: ProjectPaths | None = None, device: torch.device | None = None):
        self.paths = paths or ProjectPaths()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_split(self, config: ExperimentConfig, split: str) -> list[NLIExample]:
        spec = ConfigLoader(self.paths).dataset(config.dataset)
        return DatasetFactory.create(spec, self.paths.data).load(split, config.limit)

    def train(self, config: ExperimentConfig, *, restart: bool = False) -> dict[str, Any]:
        """Train, select on dev, then evaluate the selected checkpoint once on test."""
        run_dir = self.paths.run(config.run_id)
        if restart and run_dir.exists():
            shutil.rmtree(run_dir)
        splits = {name: self.load_split(config, name) for name in ("train", "dev", "test")}
        manifest = RunManifest.create(
            config, {name: DataFingerprint.compute(rows) for name, rows in splits.items()})
        store = StoreFactory.create(config.storage)
        store.check(config.run_id)
        if (not restart and not (run_dir / RunManifest.FILENAME).exists()
                and store.restore(config.run_id, run_dir)):
            print(f"Restored {config.run_id} from remote storage", flush=True)
        if (run_dir / RunManifest.FILENAME).exists():
            previous = RunManifest.load(run_dir)
            previous.assert_resumable(manifest)
            if (run_dir / self.RESULT).exists():
                print(f"{config.run_id} is already complete", flush=True)
                if not (run_dir / self.STORED).exists():  # an earlier upload failed
                    self._publish(config, run_dir)
                return self.result(config.run_id)
            manifest.trained = previous.trained
            manifest.tracking_id = previous.tracking_id
        manifest.save(run_dir)
        for leftover in run_dir.glob(".*.tmp"):  # half-written by a killed process
            leftover.unlink()

        RandomState.seed(config.seed)
        method = MethodRegistry.create(config)
        model, collator = method.build_model(self.device), method.build_collator()
        monitor = GPUMonitor(self.device)
        monitor.reset()
        with TrackerFactory.create(config, manifest.tracking_id) as tracker:
            trainer = method.trainer_class(model, collator, config.training, run_dir,
                                           config.seed, self.device, [TrackingCallback(tracker)])
            if not manifest.trained:
                trainer.fit(splits["train"], splits["dev"])
                manifest.trained = True
                manifest.save(run_dir)
            selected = trainer.checkpoints.load_best(model)
            evaluation = trainer.evaluator.run(model, splits["test"])
            PredictionWriter.write(run_dir / "test_predictions.csv", splits["test"], evaluation)
            result = {
                "run_id": config.run_id, "method": config.method, "name": config.name,
                "label": config.display_name, "dataset": config.dataset, "seed": config.seed,
                "smoke": config.limit is not None, "selected_step": selected["step"],
                "dev": selected["dev"], "test": evaluation.metrics,
                "test_confusion": MetricCalculator.confusion(evaluation.gold,
                                                             evaluation.predicted),
                "parameters": ParameterCounter.report(model),
                "train_seconds": trainer.state.train_seconds,
                "device": monitor.name, "peak_memory_gib": monitor.peak_gib(),
            }
            AtomicWriter.json(run_dir / self.RESULT, result)
            tracker.summarize({f"test/{name}": value for name, value in
                               evaluation.metrics.items()})
        trainer.checkpoints.clear_resume()
        self._publish(config, run_dir)
        print(f"{config.run_id}: test macro_f1={evaluation.metrics['macro_f1']:.4f}", flush=True)
        return result

    def evaluate(self, run_id: str, split: str = "test") -> dict[str, Any]:
        """Reload the selected checkpoint and score one split."""
        config, method, model = self._restore(run_id)
        examples = self.load_split(config, split)
        result = self._evaluator(config, method).run(model, examples)
        PredictionWriter.write(self.paths.run(run_id) / f"{split}_predictions.csv",
                               examples, result)
        return result.metrics

    def benchmark(self, run_id: str, *, repeats: int = 3,
                  limit: int | None = None) -> dict[str, Any]:
        """Measure inference latency on the test split."""
        config, method, model = self._restore(run_id)
        benchmark = LatencyBenchmark(method.build_collator(), self.device,
                                     config.training.eval_batch_size,
                                     config.training.eval_precision, repeats=repeats)
        report = benchmark.run(model, self.load_split(config, "test")[:limit])
        AtomicWriter.json(self.paths.run(run_id) / "latency.json", report)
        self._publish(config, self.paths.run(run_id))
        return report

    def analyze(self, run_id: str, kind: str) -> dict[str, Any]:
        """Run the shared error analysis or one provided by the method."""
        config, method, model = self._restore(run_id)
        analyzers = {"errors": ErrorAnalyzer(), **method.analyzers()}
        if kind not in analyzers:
            raise ValueError(f"{config.method} supports these analyses: {sorted(analyzers)}")
        report = analyzers[kind].analyze(AnalysisContext(
            model, self._evaluator(config, method), self.load_split(config, "dev"),
            self.load_split(config, "test")))
        AtomicWriter.json(self.paths.run(run_id) / f"analysis_{kind}.json", report)
        self._publish(config, self.paths.run(run_id))
        return report

    def result(self, run_id: str) -> dict[str, Any]:
        return json.loads((self.paths.run(run_id) / self.RESULT).read_text(encoding="utf-8"))

    def _evaluator(self, config: ExperimentConfig, method: BaseMethod) -> Evaluator:
        return Evaluator(method.build_collator(), self.device,
                         config.training.eval_batch_size, config.training.eval_precision)

    def _restore(self, run_id: str):
        run_dir = self.paths.run(run_id)
        config = RunManifest.load(run_dir).experiment
        method = MethodRegistry.create(config)
        model = method.build_model(self.device)
        CheckpointManager(run_dir).load_best(model)
        return config, method, model

    def pull(self, run_id: str) -> None:
        """Download a stored run from the Hugging Face Hub."""
        run_dir = self.paths.run(run_id)
        if (run_dir / RunManifest.FILENAME).exists():
            raise FileExistsError(f"{run_dir} already exists")
        if not HuggingFaceStore().restore(run_id, run_dir):
            raise FileNotFoundError(f"{run_id} is not stored on the Hugging Face Hub")

    def _publish(self, config: ExperimentConfig, run_dir: Path) -> None:
        if config.storage.backend != "none":
            location = StoreFactory.create(config.storage).upload(run_dir)
            AtomicWriter.text(run_dir / self.STORED, location + "\n")
            print(f"Stored at {location}", flush=True)
