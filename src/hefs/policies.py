"""Label acquisition policies. They never receive target labels.

Budgets count completed synchronous feedback requests (including abstentions),
not warm-up labels or expert-rule insertions. The latter are reported separately.
"""
from dataclasses import dataclass
from numbers import Integral
import math
import numpy as np

@dataclass
class QueryBudget:
    limit: int | None = None
    used: int = 0

    def __post_init__(self):
        if self.limit is not None and (not isinstance(self.limit, Integral) or isinstance(self.limit, bool) or self.limit < 0):
            raise ValueError('limit must be a nonnegative integer or None')
        if not isinstance(self.used, Integral) or self.used < 0 or (self.limit is not None and self.used > self.limit):
            raise ValueError('invalid used budget')

    @property
    def available(self):
        return self.limit is None or self.used < self.limit

    @property
    def remaining(self):
        return None if self.limit is None else self.limit - self.used

    def charge(self):
        if not self.available:
            raise RuntimeError('label request budget exhausted')
        self.used += 1

class AllLabels:
    def should_query(self, prediction, budget):
        return budget.available

class RandomBudget:
    """Fixed, ex ante random subset of online observation IDs; no target access."""
    def __init__(self, horizon, queries, seed=42):
        if not isinstance(horizon, Integral) or not isinstance(queries, Integral) or not 0 <= queries <= horizon or horizon < 1:
            raise ValueError('require integer 0 <= queries <= horizon and horizon >= 1')
        self.horizon = int(horizon)
        self.selected = frozenset(int(i) for i in np.random.default_rng(seed).choice(horizon, size=queries, replace=False))

    def should_query(self, prediction, budget):
        if not 0 <= prediction.observation_id < self.horizon:
            raise ValueError('observation outside declared online horizon')
        return budget.available and prediction.observation_id in self.selected

class MarginBudget:
    """Ask when |native signed score| <= threshold and budget remains.

    This is a new illustrative acquisition policy, NOT calibrated uncertainty,
    NOT EFNN-Act, and NOT a claim of model-agnostic comparability of margins.
    """
    def __init__(self, threshold=0.25):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError('threshold must be finite and nonnegative')
        self.threshold = float(threshold)

    def should_query(self, prediction, budget):
        return budget.available and abs(prediction.score) <= self.threshold
