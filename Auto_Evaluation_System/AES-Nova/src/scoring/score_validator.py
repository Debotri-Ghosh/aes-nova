"""Stage 8: Score validation — Welford running stats, bootstrap confidence
interval, consistency flagging, and bias detection."""
import random

import numpy as np


class _Welford:
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, x: float):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        return self.m2 / self.n if self.n > 1 else 0.0

    @property
    def std(self) -> float:
        return self.variance ** 0.5


class ScoreValidator:
    def __init__(self, bootstrap_resamples: int = 1000, std_threshold: float = 1.8, seed: int = 42):
        self.B = bootstrap_resamples
        self.std_threshold = std_threshold
        self._rng = random.Random(seed)

    def _bootstrap_ci(self, component_scores: list, weights: list, confidence: float = 0.95):
        if len(component_scores) < 2:
            val = component_scores[0] if component_scores else 0.0
            return (round(val, 2), round(val, 2))

        means = []
        n = len(component_scores)
        for _ in range(self.B):
            idx = [self._rng.randrange(n) for _ in range(n)]
            w = sum(weights[i] for i in idx)
            means.append(sum(component_scores[i] * weights[i] for i in idx) / w)

        means.sort()
        alpha = 1 - confidence
        lo_idx = int((alpha / 2) * self.B)
        hi_idx = int((1 - alpha / 2) * self.B) - 1
        lo_idx = max(0, min(lo_idx, self.B - 1))
        hi_idx = max(0, min(hi_idx, self.B - 1))
        return (round(means[lo_idx], 2), round(means[hi_idx], 2))

    def validate(self, component_scores: list, original_score: float, weights: list = None,
                 expected_range: tuple = None) -> dict:
        weights = weights or [1.0] * len(component_scores)
        welford = _Welford()
        for s in component_scores:
            welford.update(s)

        original_score = round(original_score, 2)
        ci = self._bootstrap_ci(component_scores, weights)
        final_score = round(min(max(original_score, ci[0]), ci[1]), 2)

        consistency_flag = "REVIEW_RECOMMENDED" if welford.std > self.std_threshold else "OK"

        bias_flag = None
        if expected_range is not None:
            lo, hi = expected_range
            if final_score < lo:
                bias_flag = "UNDERPREDICT"
            elif final_score > hi:
                bias_flag = "OVERPREDICT"

        return {
            "final_score": final_score,
            "original_score": original_score,
            "confidence_interval": ci,
            "consistency_flag": consistency_flag,
            "bias_flag": bias_flag,
            "std_dev": round(welford.std, 4),
        }
