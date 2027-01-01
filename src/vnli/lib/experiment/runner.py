"""Runs one experiment from configuration to stored result."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch

from vnli.lib.config import ConfigLoader, ExperimentConfig
from vnli.lib.data import DataFingerprint, DatasetFactory, NLIExample
from vnli.lib.evaluation import (
    ErrorAnalyzer,
    Evaluator,
    MetricCalculator,
    PredictionWriter,
    RepresentationWriter,
)
from vnli.lib.evaluation.analysis import AnalysisContext
from vnli.lib.experiment.card import ModelCard
from vnli.lib.experiment.manifest import RunManifest
from vnli.lib.io import AtomicWriter
from vnli.lib.modeling import BaseMethod, MethodRegistry
from vnli.lib.paths import ProjectPaths
from vnli.lib.profiling import GPUMonitor, LatencyBenchmark, ParameterCounter, PrecisionAuditor
from vnli.lib.storage import HuggingFaceStore, StoreFactory
from vnli.lib.tracking import BaseTracker, TrackerFactory
from vnli.lib.training import CheckpointManager
from vnli.lib.training.callbacks import HistoryCallback, TrackingCallback
from vnli.lib.training.seeding import RandomState


class ExperimentRunner:
    """Facade used by every command, notebook and remote runtime."""

    RESULT = "result.json"
    STORED = "stored_at.txt"
    SINGLE_LATENCY_EXAMPLES = 200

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
                                           config.seed, self.device, [
                                               HistoryCallback(config.tracking.every_steps),
                                               TrackingCallback(tracker,
                                                                config.tracking.every_steps)])
            if not manifest.trained:
                trainer.fit(splits["train"], splits["dev"])
                manifest.trained = True
                manifest.save(run_dir)
            selected = trainer.checkpoints.load_best(model)
            evaluation = trainer.evaluator.run(model, splits["test"])
            PredictionWriter.write(run_dir, "test", splits["test"], evaluation)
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
            trainer.checkpoints.clear_resume()
            del trainer  # frees optimizer memory before inference is measured
            self._collect(config, method, model, splits, run_dir)
            self._summarize(tracker, result, run_dir)
        self._publish(config, run_dir)
        print(f"{config.run_id}: test macro_f1={evaluation.metrics['macro_f1']:.4f}", flush=True)
        return result

    def evaluate(self, run_id: str, split: str = "test") -> dict[str, Any]:
        """Reload the selected checkpoint and score one split."""
        config, method, model = self._restore(run_id)
        examples = self.load_split(config, split)
        result = self._evaluator(config, method).run(model, examples)
        PredictionWriter.write(self.paths.run(run_id), split, examples, result)
        return result.metrics

    def benchmark(self, run_id: str, *, repeats: int = 3,
                  limit: int | None = None) -> dict[str, Any]:
        """Measure inference latency on the test split."""
        config, method, model = self._restore(run_id)
        report = self._measure(config, method, model,
                               self.load_split(config, "test")[:limit], repeats)
        name = f"latency_first{limit}.json" if limit else "latency.json"
        AtomicWriter.json(self.paths.run(run_id) / name, report)
        self._publish(config, self.paths.run(run_id))
        return report

    def audit(self, run_id: str) -> dict[str, Any]:
        """Record the number formats used by a trained run."""
        config, method, model = self._restore(run_id)
        batch = method.build_collator()(self.load_split(config, "dev")[:2])
        report = PrecisionAuditor(config.training, self.device).run(model, batch)
        AtomicWriter.json(self.paths.run(run_id) / "precision.json", report)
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

    def _measure(self, config: ExperimentConfig, method: BaseMethod, model,
                 examples: list[NLIExample], repeats: int = 3) -> dict[str, Any]:
        """Latency at the evaluation batch size, and for one example at a time."""
        batched, single = (
            LatencyBenchmark(method.build_collator(), self.device, size,
                             config.training.eval_precision, repeats=repeats)
            for size in (config.training.eval_batch_size, 1))
        return {**batched.run(model, examples),
                "single_example": single.run(model, examples[:self.SINGLE_LATENCY_EXAMPLES])}

    def _collect(self, config: ExperimentConfig, method: BaseMethod, model,
                 splits: dict[str, list[NLIExample]], run_dir: Path) -> None:
        """Save everything a later question may need while the model is still loaded.

        The scores are already on disk, so a failure here is reported but not raised.
        """
        evaluator = self._evaluator(config, method)
        context = AnalysisContext(model, evaluator, splits["dev"], splits["test"])
        analyzers = {"errors": ErrorAnalyzer(), **method.analyzers()}
        steps = {
            "dev predictions": lambda: PredictionWriter.write(
                run_dir, "dev", splits["dev"], evaluator.run(model, splits["dev"])),
            "latency": lambda: AtomicWriter.json(
                run_dir / "latency.json",
                self._measure(config, method, model, splits["test"])),
            **{f"{split} representations": lambda split=split: RepresentationWriter(
                evaluator).write(run_dir / f"{split}_representations.npz", model, splits[split])
               for split in ("dev", "test")},
            **{f"{kind} analysis": lambda kind=kind, analyzer=analyzer: AtomicWriter.json(
                run_dir / f"analysis_{kind}.json", analyzer.analyze(context))
               for kind, analyzer in analyzers.items()},
        }
        for title, step in steps.items():
            try:
                step()
            except Exception as error:
                print(f"COLLECTION FAILED ({title}): {error}", flush=True)

    @staticmethod
    def _summarize(tracker: BaseTracker, result: dict[str, Any], run_dir: Path) -> None:
        summary = {f"test/{name}": value for name, value in result["test"].items()}
        summary |= {f"parameters/{name}": n for name, n in result["parameters"].items()}
        summary |= {"train/seconds": result["train_seconds"],
                    "train/peak_memory_gib": result["peak_memory_gib"]}
        latency = run_dir / "latency.json"
        if latency.exists():
            report = json.loads(latency.read_text(encoding="utf-8"))
            summary |= {f"latency/{key}": report[key]
                        for key in ("ms_per_example", "batch_size", "peak_memory_gib", "device")}
        tracker.summarize(summary)
        names = ("manifest.json", "result.json", "latency.json", "dev_history.csv",
                 "train_history.csv", "dev_predictions.csv", "test_predictions.csv",
                 "analysis_errors.json", "analysis_gate.json")  # files without dataset text
        tracker.upload([run_dir / name for name in names if (run_dir / name).exists()])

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
        """Upload a finished run. A storage outage must not turn good results into a failure."""
        if config.storage.backend == "none":
            return
        try:
            ModelCard.write(run_dir)
            location = StoreFactory.create(config.storage).upload(run_dir)
        except Exception as error:
            (run_dir / self.STORED).unlink(missing_ok=True)
            print(f"UPLOAD FAILED: {error}\nResults are safe in {run_dir}. "
                  "Run the same train command again to retry only the upload.", flush=True)
            return
        AtomicWriter.text(run_dir / self.STORED, location + "\n")
        print(f"Stored at {location}", flush=True)
