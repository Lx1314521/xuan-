from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


Mode = Literal["min", "max"]


@dataclass
class EarlyStopping:
    """
    Simple early stopping helper.

    Usage:
        es = EarlyStopping(mode="min", patience=10)
        for epoch in ...:
            val = ...
            if es.step(val):
                break
    """

    mode: Mode = "min"
    min_delta: float = 0.0
    patience: int = 10

    best: Optional[float] = None
    num_bad_epochs: int = 0

    def step(self, metric: float) -> bool:
        if self.best is None:
            self.best = float(metric)
            self.num_bad_epochs = 0
            return False

        metric = float(metric)
        improved = self._is_improvement(metric, self.best)
        if improved:
            self.best = metric
            self.num_bad_epochs = 0
            return False

        self.num_bad_epochs += 1
        return self.num_bad_epochs >= self.patience

    def _is_improvement(self, current: float, best: float) -> bool:
        if self.mode == "min":
            return current < (best - self.min_delta)
        if self.mode == "max":
            return current > (best + self.min_delta)
        raise ValueError(f"Unknown mode: {self.mode}")

