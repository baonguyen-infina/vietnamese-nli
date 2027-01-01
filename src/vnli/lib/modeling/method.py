"""Plug-in point that lets the library run a method without importing it."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

from vnli.lib.modeling.base import BaseNLIModel
from vnli.lib.modeling.registry import Registry

if TYPE_CHECKING:
    from vnli.lib.config.schema import ExperimentConfig
    from vnli.lib.data.batching import BaseCollator
    from vnli.lib.evaluation.analysis import BaseAnalyzer
    from vnli.lib.training.trainer import BaseTrainer


class BaseMethod(ABC):
    """Abstract factory for one research direction."""

    name: str
    trainer_class: type[BaseTrainer]

    def __init__(self, config: ExperimentConfig):
        self.config = config

    @abstractmethod
    def build_model(self, device: torch.device) -> BaseNLIModel:
        """Create the model on ``device``."""

    @abstractmethod
    def build_collator(self) -> BaseCollator:
        """Create the matching collator."""

    def analyzers(self) -> dict[str, BaseAnalyzer]:
        """Method-specific analyses, by name."""
        return {}


class MethodRegistry:
    """Filled by each method package when it is imported."""

    _registry: Registry[type[BaseMethod]] = Registry("method")

    @classmethod
    def register(cls, method: type[BaseMethod]) -> type[BaseMethod]:
        cls._registry.register(method.name, method)
        return method

    @classmethod
    def create(cls, config: ExperimentConfig) -> BaseMethod:
        return cls._registry.get(config.method)(config)
