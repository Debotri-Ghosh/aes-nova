"""Fit the Stage 7 holistic weights on the ASAP-AES dev split (paper: "minimise RMSE on 10% dev split,
rounded to nearest 0.05"). Writes models/holistic_weights.json, which Stage 7 then uses instead of the
paper's fixed weights. Delete that file to go back to the paper's weights.

With a known ASAP prompt, transfer confidence is 1 and S_xfer equals the weighted mean of the other four
components, so its weight cancels out. S_xfer therefore keeps the paper's 0.10 (it matters only for
unfamiliar prompts) and the fit chooses how the remaining 0.90 is split across S_disc, S_trait, S_pair, S_sem.

    python scripts/fit_weights.py            # score the dev split (cached) and fit
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.optimize import minimize

from pipeline.common import MODELS_DIR
from pipeline.metrics import agreement_metrics
from pipeline.stage7_holistic import FITTED_WEIGHTS_PATH, WEIGHTS

BASE = ["s_disc", "s_trait", "s_pair", "s_sem"]
XFER_WEIGHT = WEIGHTS["s_xfer"]
GRID = 0.05
CACHE = MODELS_DIR / "cache" / "dev_components.json"


def dev_components() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    from train import SPLIT_PATH, load_asap
    from pipeline.orchestrator import AESNovaPipeline
    df = load_asap()
    dev = df[df["essay_id"].isin(set(json.loads(SPLIT_PATH.read_text())["dev"]))]
    pipe = AESNovaPipeline()
    rows = []
    for i, r in enumerate(dev.itertuples(), 1):
        c = pipe.score(r.essay, prompt_id=int(r.essay_set))["component_scores"]
        rows.append({"essay_id": int(r.essay_id), "prompt": int(r.essay_set), "human": float(r.score),
                     **{k: c[k] for k in BASE}})
        if i % 100 == 0:
            print(f"  scored {i}/{len(dev)} dev essays", flush=True)
    data = {"gnn_weights": str((MODELS_DIR / "graphsage_weights.pt").stat().st_mtime), "rows": rows}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(data))
    return data


def predict(C: np.ndarray, base_weights: np.ndarray) -> np.ndarray:
    # With transfer confidence 1, S = sum(w_k s_k) / sum(w_k) over the four base components.
    return np.clip(C @ base_weights / base_weights.sum(), 1, 10)


def round_to_grid(v: np.ndarray, total: float) -> np.ndarray:
    units = int(round(total / GRID))
    raw = v / v.sum() * units
    out = np.floor(raw)
    for i in np.argsort(-(raw - out))[: units - int(out.sum())]:
        out[i] += 1
    return out * GRID


def main():
    data = dev_components()
    rows = data["rows"]
    C = np.array([[r[k] for k in BASE] for r in rows])
    y = np.array([r["human"] for r in rows])

    res = minimize(lambda v: np.mean((C @ v - y) ** 2), np.full(4, 0.25), method="SLSQP",
                   bounds=[(0, 1)] * 4, constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}])
    fitted = round_to_grid(np.clip(res.x, 0, None), 1 - XFER_WEIGHT)
    weights = {k: round(float(w), 2) for k, w in zip(BASE, fitted)} | {"s_xfer": XFER_WEIGHT}

    paper = np.array([WEIGHTS[k] for k in BASE])
    before = agreement_metrics(y.tolist(), predict(C, paper).tolist())
    after = agreement_metrics(y.tolist(), predict(C, fitted).tolist())
    report = {k: {"paper": before[k], "fitted": after[k]} for k in ("qwk", "pearson_r", "rmse", "mae", "machine_mean")}
    report["human_mean"] = before["human_mean"]

    FITTED_WEIGHTS_PATH.write_text(json.dumps({
        "weights": weights, "paper_weights": WEIGHTS, "unrounded_simplex": dict(zip(BASE, np.round(res.x, 4).tolist())),
        "n_dev": len(rows), "dev_metrics": report,
        "note": "Fitted by scripts/fit_weights.py on the ASAP-AES dev split; delete this file to use the paper's weights.",
    }, indent=2))
    print(f"Dev essays: {len(rows)}")
    print("Unrounded fit (sum 1):", dict(zip(BASE, np.round(res.x, 3).tolist())))
    print("Paper weights :", WEIGHTS)
    print("Fitted weights:", weights)
    for k, v in report.items():
        print(f"  {k:13s} {v}")
    print(f"Saved {FITTED_WEIGHTS_PATH.name}")


if __name__ == "__main__":
    main()
