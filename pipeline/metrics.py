"""Human-machine agreement metrics for batch scoring and benchmarking."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

BIAS_TOLERANCE = 0.5


def agreement_metrics(human, machine, previews=None) -> dict:
    h, m = np.asarray(human, dtype=float), np.asarray(machine, dtype=float)
    hb, mb = np.clip(np.rint(h), 1, 10).astype(int), np.clip(np.rint(m), 1, 10).astype(int)
    varied = len(h) > 1 and h.std() > 0 and m.std() > 0
    gap = m.mean() - h.mean()
    direction = "UNDERPREDICT" if gap < -BIAS_TOLERANCE else ("OVERPREDICT" if gap > BIAS_TOLERANCE else "BALANCED")
    order = np.argsort(-np.abs(h - m))[:5]
    previews = previews or [""] * len(h)
    return {
        "qwk": round(float(cohen_kappa_score(hb, mb, weights="quadratic", labels=list(range(1, 11)))), 3)
        if len(set(hb) | set(mb)) > 1 else None,
        "pearson_r": round(float(pearsonr(h, m)[0]), 3) if varied else None,
        "spearman_rho": round(float(spearmanr(h, m)[0]), 3) if varied else None,
        "rmse": round(float(np.sqrt(np.mean((h - m) ** 2))), 3),
        "mae": round(float(np.mean(np.abs(h - m))), 3),
        "bias_direction": direction,
        "machine_mean": round(float(m.mean()), 2),
        "human_mean": round(float(h.mean()), 2),
        "mean_gap": round(float(abs(gap)), 2),
        "total_essays": int(len(h)),
        "top_mismatches": [{"essay_preview": previews[i][:120], "human": round(float(h[i]), 2),
                            "machine": round(float(m[i]), 2), "gap": round(float(abs(h[i] - m[i])), 2)}
                           for i in order],
    }
