"""Benchmark the full 9-stage pipeline on the ASAP-AES test split (models/split.json from train.py).

    python scripts/evaluate.py                 # whole test split (~1,300 essays)
    python scripts/evaluate.py --limit 200     # stratified subset, faster
    python scripts/evaluate.py --gnn-only      # Stage 4 GNN alone, for comparison
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from pipeline.common import ROOT
from pipeline.metrics import agreement_metrics

RESULTS_DIR = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max essays, sampled evenly across prompts")
    ap.add_argument("--prompt-id", type=int, default=None)
    ap.add_argument("--gnn-only", action="store_true")
    args = ap.parse_args()

    from train import SPLIT_PATH, load_asap
    if not SPLIT_PATH.exists():
        sys.exit("models/split.json not found; run python train.py first.")
    df = load_asap()
    test = df[df["essay_id"].isin(set(json.loads(SPLIT_PATH.read_text())["test"]))]
    if args.prompt_id:
        test = test[test["essay_set"] == args.prompt_id]
    if args.limit and args.limit < len(test):
        per_prompt = max(1, args.limit // test["essay_set"].nunique())
        test = test.groupby("essay_set").sample(n=min(per_prompt, test["essay_set"].value_counts().min()),
                                                random_state=42)
    print(f"Evaluating {'GNN only' if args.gnn_only else 'full pipeline'} on {len(test)} test essays...")

    from pipeline.orchestrator import AESNovaPipeline
    pipe = AESNovaPipeline()
    if not pipe.gnn.trained:
        print("WARNING: no trained GNN weights; results reflect a randomly initialised Stage 4.")

    machine, t0 = [], time.time()
    for i, row in enumerate(test.itertuples(), 1):
        if args.gnn_only:
            from pipeline.common import embed, split_sentences
            sents = split_sentences(row.essay) or [row.essay]
            g = pipe.gnn.analyze(sents, embed(sents), pipe.tagger.tag(sents)["roles"])
            machine.append((g["arg_clarity"] + g["coherence"] + g["org_structure"]) / 3)
        else:
            machine.append(pipe.score(row.essay, prompt_id=int(row.essay_set))["final_score"])
        if i % 50 == 0:
            print(f"  {i}/{len(test)} ({(time.time() - t0) / i:.2f}s/essay)", flush=True)

    test = test.assign(machine=machine)
    overall = agreement_metrics(test["score"].tolist(), machine, test["essay"].tolist())
    per_prompt = {int(p): agreement_metrics(g["score"].tolist(), g["machine"].tolist())["qwk"]
                  for p, g in test.groupby("essay_set")}
    print("\nPer-prompt QWK:", per_prompt)
    print(f"Mean per-prompt QWK: {np.mean([v for v in per_prompt.values() if v is not None]):.3f}")
    print(f"Overall: QWK {overall['qwk']} | Pearson {overall['pearson_r']} | Spearman {overall['spearman_rho']} | "
          f"RMSE {overall['rmse']} | MAE {overall['mae']} | bias {overall['bias_direction']} "
          f"(machine {overall['machine_mean']} vs human {overall['human_mean']})")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"eval_{'gnn' if args.gnn_only else 'full'}_{len(test)}.json"
    out.write_text(json.dumps({"overall": overall, "per_prompt_qwk": per_prompt, "n": len(test),
                               "seconds_per_essay": round((time.time() - t0) / len(test), 3)}, indent=2))
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
