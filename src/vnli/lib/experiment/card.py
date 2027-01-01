from __future__ import annotations

import json
from pathlib import Path

from vnli.lib.experiment.manifest import RunManifest
from vnli.lib.io import AtomicWriter


class ModelCard:
    """README shown on the Hugging Face page of a run."""

    @staticmethod
    def write(run_dir: Path) -> None:
        config = RunManifest.load(run_dir).experiment
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        bases = [config.model[key] for key in ("encoder", "decoder") if config.model.get(key)]
        latency = run_dir / "latency.json"
        speed = (json.loads(latency.read_text(encoding="utf-8")) if latency.exists() else None)
        lines = ["---", "language: vi", "library_name: pytorch",
                 "pipeline_tag: text-classification", "base_model:",
                 *(f"- {name}" for name in bases), "tags: [nli, vietnamese]", "---", "",
                 f"# {config.display_name} on {config.dataset} (seed {config.seed})", ""]
        if result["smoke"]:
            lines += ["**Pipeline test on 48 examples. The scores are meaningless.**", ""]
        lines += ["| Split | Macro-F1 | Accuracy |", "|---|---|---|",
                  *(f"| {split} | {result[split]['macro_f1']:.4f} | "
                    f"{result[split]['accuracy']:.4f} |" for split in ("dev", "test")), "",
                  f"- Parameters: {result['parameters']['total']:,} "
                  f"({result['parameters']['trainable']:,} trained)",
                  f"- Training: {result['train_seconds'] / 60:.1f} min on {result['device']}, "
                  f"peak {result['peak_memory_gib']:.1f} GiB"]
        if speed:
            lines.append(f"- Latency: {speed['ms_per_example']:.2f} ms/example, batch "
                         f"{speed['batch_size']}, {speed['device']}")
        lines += ["", "`best.pt` contains the trained weights; frozen 4-bit decoder weights come "
                  "from the base model. Example ids refer to the original dataset.",
                  "", "The licences of the base models apply.", ""]
        AtomicWriter.text(run_dir / "README.md", "\n".join(lines))
