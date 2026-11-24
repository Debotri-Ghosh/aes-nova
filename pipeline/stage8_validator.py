"""Stage 8 — Consistency check (Welford) and bootstrap confidence interval (B=1000)."""
import math

import numpy as np

STD_THRESHOLD = 1.8
BOOTSTRAP_RUNS = 1000


def welford(values) -> tuple:
    n, mean, m2 = 0, 0.0, 0.0
    for x in values:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    variance = m2 / (n - 1) if n > 1 else 0.0
    return mean, variance


class ScoreValidator:
    def __init__(self, runs: int = BOOTSTRAP_RUNS, seed: int = 42):
        self.runs = runs
        self.seed = seed

    def validate(self, components: dict, final_score: float, weights: dict = None) -> dict:
        """components: all component scores (Welford). weights: the subset used for the weighted
        bootstrap mean, so the CI is on the same scale as the holistic weighted score."""
        _, variance = welford(components.values())
        std = math.sqrt(variance)

        weights = weights or {k: 1.0 for k in components}
        keys = [k for k in weights if k in components and weights[k] > 0]  # zero-weight draws would divide by 0
        scores = np.array([components[k] for k in keys], dtype=float)
        w = np.array([weights[k] for k in keys], dtype=float)
        rng = np.random.default_rng(self.seed)
        idx = rng.integers(0, len(keys), size=(self.runs, len(keys)))
        means = (scores[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
        lo, hi = np.clip(np.percentile(means, [2.5, 97.5]), 1.0, 10.0)

        flagged = std > STD_THRESHOLD
        return {
            "final_score": round(final_score, 2),
            "ci_lower": round(float(lo), 2),
            "ci_upper": round(float(hi), 2),
            "std_dev": round(std, 4),
            "consistency_flag": bool(flagged),
            "review_recommended": bool(flagged),
            "bootstrap_runs": self.runs,
        }
