"""Shared training loop: accumulation, dev selection, early stopping and exact resume."""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vnli.lib.config.schema import TrainingConfig
from vnli.lib.data.batching import BaseCollator, ResumableSampler
from vnli.lib.data.records import NLIExample
from vnli.lib.evaluation.evaluator import Evaluator
from vnli.lib.io import AtomicWriter
from vnli.lib.modeling.base import BaseNLIModel
from vnli.lib.modeling.precision import Precision
from vnli.lib.training.callbacks import Callback, EarlyStoppingCallback, EMACallback
from vnli.lib.training.checkpoint import CheckpointManager
from vnli.lib.training.optimizer import OptimizerFactory
from vnli.lib.training.seeding import RandomState


@dataclass
class TrainingState:
    """Position in training; saved in every resume checkpoint."""

    epoch: int = 0
    micro_batch: int = 0  # micro-batches already consumed in ``epoch``
    step: int = 0  # optimizer updates
    best_metric: float = -math.inf
    best_step: int = 0
    should_stop: bool = False
    train_seconds: float = 0.0


class BaseTrainer:
    """Selects checkpoints on dev Macro-F1 only. The test split never enters this class."""

    SELECTION_METRIC = "macro_f1"

    def __init__(self, model: BaseNLIModel, collator: BaseCollator, config: TrainingConfig,
                 run_dir: Path, seed: int, device: torch.device,
                 callbacks: Sequence[Callback] = ()):
        self.model, self.collator, self.config = model, collator, config
        self.run_dir, self.seed, self.device = Path(run_dir), seed, device
        self.callbacks = [*self.default_callbacks(), *callbacks]
        self.checkpoints = CheckpointManager(self.run_dir)
        self.evaluator = Evaluator(collator, device, config.eval_batch_size,
                                   config.eval_precision)
        self.precision = Precision(config.precision, device)
        self.state = TrainingState()
        self.history: list[dict] = []
        self.optimizer = self.scheduler = None

    def default_callbacks(self) -> list[Callback]:
        callbacks: list[Callback] = []
        if self.config.ema_decay is not None:
            callbacks.append(EMACallback(self.config.ema_decay, self.config.ema_start_step))
        callbacks.append(EarlyStoppingCallback(self.config.patience))
        return callbacks

    def fit(self, train: Sequence[NLIExample], dev: Sequence[NLIExample]) -> TrainingState:
        if not train or not dev:
            raise ValueError("Training needs non-empty train and dev splits")
        config = self.config
        sampler = ResumableSampler(len(train), self.seed)
        loader = DataLoader(
            train, batch_size=config.batch_size, sampler=sampler, collate_fn=self.collator,
            num_workers=config.num_workers, pin_memory=self.device.type == "cuda",
            generator=torch.Generator().manual_seed(self.seed))
        batches_per_epoch = math.ceil(len(train) / config.batch_size)
        steps_per_epoch = math.ceil(batches_per_epoch / config.gradient_accumulation)
        total_steps = steps_per_epoch * config.epochs
        if config.max_steps:
            total_steps = min(total_steps, config.max_steps)
        self.optimizer, self.scheduler = OptimizerFactory(config).create(self.model, total_steps)
        for callback in self.callbacks:
            callback.on_train_start(self)
        self._restore()

        clock = time.perf_counter()
        while (self.state.epoch < config.epochs and self.state.step < total_steps
               and not self.state.should_stop):
            sampler.seek(self.state.epoch, self.state.micro_batch * config.batch_size)
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            for micro, batch in enumerate(loader, start=self.state.micro_batch + 1):
                loss = self._backward(batch)
                if micro % config.gradient_accumulation and micro != batches_per_epoch:
                    continue
                self._update(micro, loss)
                finished = self.state.step >= total_steps
                if config.eval_every_steps and (
                        self.state.step % config.eval_every_steps == 0 or finished):
                    self.state.train_seconds += time.perf_counter() - clock
                    self._evaluate(dev)
                    clock = time.perf_counter()
                if (config.resume_every_steps and not finished and micro != batches_per_epoch
                        and self.state.step % config.resume_every_steps == 0):
                    self._save_resume()
                if finished or self.state.should_stop:
                    break
            else:
                self.state.epoch += 1
                self.state.micro_batch = 0
            if config.eval_every_steps is None:
                self.state.train_seconds += time.perf_counter() - clock
                self._evaluate(dev)
                clock = time.perf_counter()
            # Saved after the epoch's evaluation, so resuming can never skip it.
            self._save_resume()

        if self.state.best_step == 0:
            raise RuntimeError("No eligible dev evaluation happened. With EMA enabled, training "
                               "must run past training.ema_start_step.")
        return self.state

    def _backward(self, batch: dict[str, torch.Tensor]) -> float:
        batch = {name: tensor.to(self.device, non_blocking=True)
                 for name, tensor in batch.items()}
        with self.precision.autocast():
            loss = self.model(batch).loss
        value = float(loss.detach())
        if not math.isfinite(value):
            raise RuntimeError(f"Non-finite loss after step {self.state.step}: {value}")
        (loss / self.config.gradient_accumulation).backward()
        return value

    def _update(self, micro: int, loss: float) -> None:
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], self.config.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.state.step += 1
        self.state.micro_batch = micro
        for callback in self.callbacks:
            callback.on_step_end(self, loss)

    def _evaluate(self, dev: Sequence[NLIExample]) -> None:
        if not all(callback.ready_for_selection() for callback in self.callbacks):
            return
        with ExitStack() as stack:
            for callback in self.callbacks:
                stack.enter_context(callback.evaluation_weights(self))
            metrics = self.evaluator.run(self.model, dev).metrics
            score = metrics[self.SELECTION_METRIC]
            improved = score > self.state.best_metric
            if improved:
                self.state.best_metric, self.state.best_step = score, self.state.step
                self.checkpoints.save_best(self.model, {"step": self.state.step,
                                                        "dev": metrics})
        self.model.train()
        for callback in self.callbacks:
            callback.on_evaluate(self, metrics, improved)
        self.history.append({"step": self.state.step, "improved": improved, **metrics})
        AtomicWriter.csv(self.run_dir / "dev_history.csv", self.history)
        print(f"step {self.state.step}: dev {self.SELECTION_METRIC}={score:.4f}"
              f"{'  (best)' if improved else ''}", flush=True)

    def _save_resume(self) -> None:
        self.checkpoints.save_resume({
            "state": asdict(self.state), "history": self.history,
            "model": self.model.trainable_state(),
            "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
            "callbacks": {type(c).__name__: c.state_dict() for c in self.callbacks},
            "random": RandomState.capture(),
        })

    def _restore(self) -> None:
        payload = self.checkpoints.load_resume()
        if payload is None:
            return
        self.state = TrainingState(**payload["state"])
        self.history = payload["history"]
        self.model.load_trainable_state(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        for callback in self.callbacks:
            callback.load_state_dict(payload["callbacks"][type(callback).__name__])
        RandomState.restore(payload["random"])
        print(f"Resumed at step {self.state.step}", flush=True)
