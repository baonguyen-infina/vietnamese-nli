"""Commands that do not run models."""
from __future__ import annotations

import json

from vnli.cli.base import BaseCommand
from vnli.lib.config import ConfigLoader
from vnli.lib.experiment import ExperimentMatrix, SeedAggregator
from vnli.lib.io import AtomicWriter
from vnli.lib.reporting import (
    FigureExporter,
    LatexTableExporter,
    MarkdownTableExporter,
    ResultCollector,
)
from vnli.lib.runtime import EnvironmentDoctor, ProjectPackager, RuntimeFactory
from vnli.lib.runtime.modal import ModalVolumeReader


class DoctorCommand(BaseCommand):
    name = "doctor"
    help = "check GPU, precision, disk, packages and credentials"

    def execute(self, args):
        checks = EnvironmentDoctor(self.paths).run()
        for check in checks:
            status = "OK  " if check.passed else ("FAIL" if check.required else "WARN")
            print(f"{status} {check.name}: {check.detail}")
        return int(any(check.required and not check.passed for check in checks))


class ReportCommand(BaseCommand):
    name = "report"
    help = "aggregate finished runs over seeds into tables and figures"

    def configure(self, parser):
        parser.add_argument("--method", choices=["grip", "sahlm"])
        parser.add_argument("--format", choices=["markdown", "latex"], default="markdown")

    def execute(self, args):
        results = ResultCollector(self.paths.runs).collect(args.method)
        exporter = LatexTableExporter() if args.format == "latex" else MarkdownTableExporter()
        table = exporter.export(SeedAggregator.aggregate(results))
        folder = self.paths.outputs / "reports" / (args.method or "all")
        suffix = "tex" if args.format == "latex" else "md"
        AtomicWriter.text(folder / f"macro_f1.{suffix}", table)
        rows = [{"run_id": r["run_id"], "label": r["label"], "dataset": r["dataset"],
                 "seed": r["seed"], "macro_f1": r["test"]["macro_f1"],
                 "accuracy": r["test"]["accuracy"],
                 "total_parameters": r["parameters"]["total"],
                 "trainable_parameters": r["parameters"]["trainable"],
                 "latency_ms": r.get("latency", {}).get("ms_per_example", ""),
                 "latency_device": r.get("latency", {}).get("device", "")} for r in results]
        AtomicWriter.csv(folder / "runs.csv", rows)
        self._figures(folder, args.method)
        print(table)
        print(f"Saved to {folder}")
        return 0

    def _figures(self, folder, method) -> None:
        for path in sorted(self.paths.runs.glob(f"{method or '*'}-*/analysis_errors.json")):
            report = json.loads(path.read_text(encoding="utf-8"))
            FigureExporter.confusion(report["confusion_matrix"], report["labels"],
                                     folder / f"confusion_{path.parent.name}.pdf")


class FetchCommand(BaseCommand):
    name = "fetch"
    help = "copy all results from Modal to this machine (without checkpoints)"

    def configure(self, parser):
        parser.add_argument("--checkpoints", action="store_true", help="also copy best.pt files")

    def execute(self, args):
        saved = ModalVolumeReader(self.paths.outputs).fetch(checkpoints=args.checkpoints)
        print(f"{len(saved)} files saved to {self.paths.outputs}")
        return 0


class PackCommand(BaseCommand):
    name = "pack"
    help = "create the source zip for Colab (no secrets, data or outputs)"

    def execute(self, args):
        print(ProjectPackager(self.paths.root).pack())
        return 0


class SubmitCommand(BaseCommand):
    name = "submit"
    help = "run train jobs on Colab, Modal or this machine"

    def configure(self, parser):
        self.add_grid_arguments(parser)
        parser.add_argument("--runtime", required=True,
                            help="colab, modal_h200 or local_smoke (configs/runtime)")
        parser.add_argument("--gpu", help="override the GPU type of the runtime")
        parser.add_argument("--dry-run", action="store_true", help="only list the jobs")
        parser.add_argument("--preflight", action="store_true",
                            help="rehearse every stage of each run instead of training it")

    def execute(self, args):
        jobs = self.jobs(args)
        for job in jobs:
            print("vnli " + " ".join(job))
        if not args.dry_run:
            RuntimeFactory.create(args.runtime, self.paths, {"gpu": args.gpu}).submit(jobs)
        return 0

    def jobs(self, args) -> list[list[str]]:
        """One ``train`` job per run. Paths are relative because the remote root differs."""
        matrix = ExperimentMatrix(ConfigLoader(self.paths))
        matrix.expand(args.config, args.dataset, args.seed, smoke=args.smoke,
                      overrides=args.overrides)  # validates every run before paying for a GPU
        extra = [part for item in args.overrides for part in ("--set", item)]
        if args.smoke and not args.preflight:  # preflight is always a smoke run
            extra.append("--smoke")
        root = self.paths.root.resolve()
        command = "preflight" if args.preflight else "train"
        return [[command, "--config", path.resolve().relative_to(root).as_posix(),
                 "--dataset", dataset, "--seed", str(seed), *extra]
                for seed in args.seed for dataset in args.dataset
                for path in matrix.files(args.config)]
