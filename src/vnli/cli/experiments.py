"""Commands that run models."""
from __future__ import annotations

import gc
import json

import torch
import yaml

from vnli.cli.base import BaseCommand
from vnli.lib.config import ConfigLoader
from vnli.lib.experiment import ExperimentMatrix, ExperimentRunner


class TrainCommand(BaseCommand):
    name = "train"
    help = "train one configuration, then evaluate it on test"

    def configure(self, parser):
        parser.add_argument("--config", required=True)
        parser.add_argument("--dataset", required=True)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--smoke", action="store_true",
                            help="48 examples and 4 updates, to check the pipeline")
        parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                            dest="overrides", help="override, e.g. training.epochs=3")
        parser.add_argument("--restart", action="store_true",
                            help="discard an existing run with the same id")

    def execute(self, args):
        config = ConfigLoader(self.paths).load(args.config, args.dataset, args.seed,
                                               smoke=args.smoke, overrides=args.overrides)
        ExperimentRunner(self.paths).train(config, restart=args.restart)
        return 0


class MatrixCommand(BaseCommand):
    name = "matrix"
    help = "train configurations x datasets x seeds; finished runs are skipped"

    def configure(self, parser):
        self.add_grid_arguments(parser)
        parser.add_argument("--dry-run", action="store_true", help="only list the runs")
        parser.add_argument("--keep-going", action="store_true",
                            help="continue with the next run after a failure")

    def execute(self, args):
        experiments = ExperimentMatrix(ConfigLoader(self.paths)).expand(
            args.config, args.dataset, args.seed, smoke=args.smoke, overrides=args.overrides)
        runner, failed = ExperimentRunner(self.paths), []
        for index, config in enumerate(experiments, start=1):
            print(f"[{index}/{len(experiments)}] {config.run_id}", flush=True)
            if args.dry_run:
                continue
            try:
                runner.train(config)
            except Exception as error:
                if not args.keep_going:
                    raise
                failed.append(config.run_id)
                print(f"FAILED {config.run_id}: {error}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        if failed:
            print(f"{len(failed)} failed runs: {', '.join(failed)}")
        return int(bool(failed))


class EvaluateCommand(BaseCommand):
    name = "evaluate"
    help = "reload a trained run and score one split"

    def configure(self, parser):
        parser.add_argument("--run-id", required=True)
        parser.add_argument("--split", choices=["dev", "test"], default="test")

    def execute(self, args):
        print(json.dumps(ExperimentRunner(self.paths).evaluate(args.run_id, args.split),
                         indent=2))
        return 0


class BenchmarkCommand(BaseCommand):
    name = "benchmark"
    help = "measure inference latency of trained runs"

    def configure(self, parser):
        parser.add_argument("--run-id", nargs="+", required=True)
        parser.add_argument("--repeats", type=int, default=3)
        parser.add_argument("--limit", type=int, help="use only the first N test examples")

    def execute(self, args):
        runner = ExperimentRunner(self.paths)
        for run_id in args.run_id:
            report = runner.benchmark(run_id, repeats=args.repeats, limit=args.limit)
            print(f"{run_id}: {report['ms_per_example']:.2f} ms/example on {report['device']}")
        return 0


class AuditCommand(BaseCommand):
    name = "audit"
    help = "observe BF16, FP32 and 4-bit use of a trained run"

    def configure(self, parser):
        parser.add_argument("--run-id", required=True)

    def execute(self, args):
        report = ExperimentRunner(self.paths).audit(args.run_id)
        print(json.dumps(report, indent=2))
        return int(bool(report["problems"]))


class AnalyzeCommand(BaseCommand):
    name = "analyze"
    help = "error analysis (any method) or gate interventions (GRIP)"

    def configure(self, parser):
        parser.add_argument("--run-id", nargs="+", required=True)
        parser.add_argument("--kind", default="errors", choices=["errors", "gate"])

    def execute(self, args):
        runner = ExperimentRunner(self.paths)
        for run_id in args.run_id:
            report = runner.analyze(run_id, args.kind)
            shown = {key: value for key, value in report.items() if key != "confusions"}
            print(f"{run_id}\n{json.dumps(shown, indent=2, ensure_ascii=False)}")
        return 0


class PullCommand(BaseCommand):
    name = "pull"
    help = "download trained runs from the Hugging Face Hub"

    def configure(self, parser):
        parser.add_argument("--run-id", nargs="+", required=True)

    def execute(self, args):
        for run_id in args.run_id:
            ExperimentRunner(self.paths).pull(run_id)
            print(f"{run_id} is ready in {self.paths.run(run_id)}")
        return 0


class PromptCommand(BaseCommand):
    name = "prompt"
    help = "zero-shot or few-shot evaluation of an LLM API (paid requests)"

    def configure(self, parser):
        parser.add_argument("--config", required=True)
        parser.add_argument("--dataset", required=True, choices=list(ExperimentMatrix.DATASETS))
        parser.add_argument("--limit", type=int, help="use only the first N test examples")

    def execute(self, args):
        from vnli.lib.data import DatasetFactory
        from vnli.sahlm.prompting import (
            FewShotEvaluator,
            FewShotPrompt,
            OpenAICompatibleClient,
            PromptingConfig,
        )

        source = self.paths.root / args.config
        config = PromptingConfig.from_mapping(yaml.safe_load(source.read_text(encoding="utf-8")))
        examples_file = self.paths.configs / "sahlm/prompting/examples/demonstrations.yaml"
        examples = yaml.safe_load(examples_file.read_text(encoding="utf-8"))
        spec = ConfigLoader(self.paths).dataset(args.dataset)
        rows = DatasetFactory.create(spec, self.paths.data).load("test", args.limit)
        suffix = f"-first{args.limit}" if args.limit else ""
        output = self.paths.outputs / "prompting" / f"{config.name}-{args.dataset}{suffix}"
        client = OpenAICompatibleClient(config.model, config.max_tokens, config.temperature)
        report = FewShotEvaluator(client, FewShotPrompt(examples[args.dataset][:config.shots]),
                                  output).run(rows)
        print(json.dumps(report, indent=2))
        return 0
