"""Train the Stage 4 GraphSAGE discourse model on ASAP-AES.

1. Load data/asap-aes/training_set_rel3.tsv, normalise domain1_score to 1-10 per prompt.
2. Stratified-by-prompt 80/10/10 split (seed 42), saved to models/split.json.
3. Per essay: sentences -> Stage 1b roles -> MiniLM embeddings -> 391-d node features -> Stage 4 RST graph.
   (Stage 1 GEC is not a GNN node feature, so it is skipped here to keep feature extraction fast.)
4. Loss = MSE(mean of heads, holistic) + (1 - soft QWK) on the mean head output
   + 0.1 * per-head MSE to holistic (keeps unlabelled heads anchored)
   + per-head MSE to ASAP trait scores where they exist (prompts 7-8; see TRAIT_SOURCES).
5. Adam lr=1e-3, up to 30 epochs, early stopping (patience 5) on dev QWK.
6. Saves models/graphsage_weights.pt, models/trait_norms.json, models/asap_prompt_stats.json.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score

from pipeline.common import MODELS_DIR, ROOT, embed, split_sentences
from pipeline.stage1b_argument import ArgumentTagger
from pipeline.stage3_traits import TraitScorer
from pipeline.stage4_discourse_gnn import (FEATURE_DIM, HEADS, WEIGHTS_PATH, GraphSAGEEncoder, RSTParser, adjacency,
                                           node_features, row_normalised)
from pipeline.stage6_transfer import PROMPT_RANGES, normalize_asap

DATA_PATH = ROOT / "data" / "asap-aes" / "training_set_rel3.tsv"
CACHE_PATH = MODELS_DIR / "cache" / "asap_graphs.pt"
SPLIT_PATH = MODELS_DIR / "split.json"
MIN_REAL_ROWS = 10000
HEAD_ANCHOR_WEIGHT = 0.1

# Head -> (prompt, ASAP trait column suffix, rater scale). Coherence has no direct ASAP trait;
# prompt 8's Sentence Fluency is the closest proxy.
TRAIT_SOURCES = {
    "arg_clarity": [(7, "trait1", (0, 3)), (8, "trait1", (1, 6))],     # Ideas / Ideas & Content
    "coherence": [(8, "trait5", (1, 6))],                              # Sentence Fluency
    "org_structure": [(7, "trait2", (0, 3)), (8, "trait2", (1, 6))],   # Organization
}


def load_asap(path: Path = DATA_PATH, allow_synthetic: bool = False) -> pd.DataFrame:
    wanted = {"essay_id", "essay_set", "essay", "domain1_score"} | {
        f"rater{r}_{t}" for sources in TRAIT_SOURCES.values() for _, t, _ in sources for r in (1, 2)}
    df = pd.read_csv(path, sep="\t", encoding="latin-1", usecols=lambda c: c in wanted)
    df = df.dropna(subset=["essay", "domain1_score"])
    if len(df) < MIN_REAL_ROWS and not allow_synthetic:
        sys.exit(f"{path} has only {len(df)} essays; the real ASAP-AES set has 12,976. This looks like the "
                 "synthetic fallback. Run setup_dataset.py, or pass --allow-synthetic to train on it anyway.")
    df["essay_set"] = df["essay_set"].astype(int)
    df["score"] = [normalize_asap(r, p) for r, p in zip(df["domain1_score"], df["essay_set"])]
    for head, sources in TRAIT_SOURCES.items():
        col = np.full(len(df), np.nan)
        for prompt, trait, (lo, hi) in sources:
            cols = [f"rater1_{trait}", f"rater2_{trait}"]
            if not set(cols) <= set(df.columns):
                continue
            mask = (df["essay_set"] == prompt).to_numpy()
            avg = df.loc[mask, cols].mean(axis=1).to_numpy()
            col[mask] = 1 + 9 * (avg - lo) / (hi - lo)
        df[f"trait_{head}"] = col
    return df.reset_index(drop=True)


def make_split(df: pd.DataFrame, seed: int = 42) -> dict:
    if SPLIT_PATH.exists():
        return json.loads(SPLIT_PATH.read_text())
    rng = random.Random(seed)
    split = {"train": [], "dev": [], "test": []}
    for _, group in df.groupby("essay_set"):
        ids = group["essay_id"].tolist()
        rng.shuffle(ids)
        n_dev = n_test = round(0.1 * len(ids))
        split["test"] += ids[:n_test]
        split["dev"] += ids[n_test:n_test + n_dev]
        split["train"] += ids[n_test + n_dev:]
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(split))
    return split


def build_graph_cache(df: pd.DataFrame) -> dict:
    if CACHE_PATH.exists():
        return torch.load(CACHE_PATH)
    tagger, parser = ArgumentTagger(), RSTParser()
    sentences = [split_sentences(e) or [e] for e in df["essay"]]
    flat = [s for sents in sentences for s in sents]
    print(f"Embedding {len(flat):,} sentences from {len(df):,} essays with MiniLM (one-time cache)...")
    t = time.time()
    emb = embed(flat)
    print(f"  done in {time.time() - t:.0f}s")
    graphs, pos = {}, 0
    for essay_id, sents in zip(df["essay_id"], sentences):
        e = emb[pos:pos + len(sents)]
        pos += len(sents)
        edges = parser.parse(sents, e)
        X = node_features(sents, e, tagger.tag(sents)["roles"])
        graphs[int(essay_id)] = {"X": torch.from_numpy(X).half(), "edges": adjacency(len(sents), edges)}
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, CACHE_PATH)
    return graphs


def batch(graphs: dict, ids, targets: dict, trait_targets: dict = None):
    Xs, rows, cols, vals, graph_index, offset = [], [], [], [], [], 0
    for g, essay_id in enumerate(ids):
        item = graphs[essay_id]
        n = item["X"].shape[0]
        Xs.append(item["X"].float())
        r, c, v = item["edges"]
        rows += [x + offset for x in r]
        cols += [x + offset for x in c]
        vals += v
        graph_index += [g] * n
        offset += n
    A = row_normalised(rows, cols, vals, offset)
    y = torch.tensor([targets[i] for i in ids], dtype=torch.float32)
    if trait_targets is None:
        return torch.cat(Xs), A, torch.tensor(graph_index), y
    t = torch.tensor(np.array([trait_targets[i] for i in ids]), dtype=torch.float32)
    return torch.cat(Xs), A, torch.tensor(graph_index), y, t


def soft_qwk(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    observed = ((y - pred) ** 2).sum()
    expected = ((y[:, None] - pred[None, :]) ** 2).sum() / y.shape[0]
    return 1 - observed / expected.clamp(min=1e-8)


def to_band(x) -> np.ndarray:
    return np.clip(np.rint(np.asarray(x)), 1, 10).astype(int)


def evaluate(model, graphs, ids, targets, trait_targets=None, batch_size=256):
    model.eval()
    heads = []
    with torch.no_grad():
        for i in range(0, len(ids), batch_size):
            chunk = ids[i:i + batch_size]
            X, A, gi, _ = batch(graphs, chunk, targets)
            scores, _, _ = model(X, A, gi, len(chunk))
            heads.append(scores.numpy())
    heads = np.concatenate(heads)
    y = np.array([targets[i] for i in ids])
    p = heads.mean(axis=1)
    out = {"qwk": cohen_kappa_score(to_band(y), to_band(p), weights="quadratic"),
           "pearson": pearsonr(y, p)[0], "rmse": float(np.sqrt(np.mean((y - p) ** 2))), "preds": p}
    if trait_targets is not None:
        t = np.array([trait_targets[i] for i in ids])
        for k, head in enumerate(HEADS):
            m = ~np.isnan(t[:, k])
            if m.sum() > 1:
                out[f"trait_{head}"] = {
                    "pearson": float(pearsonr(t[m, k], heads[m, k])[0]),
                    "pearson_vs_mean_head": float(pearsonr(t[m, k], p[m])[0]),
                    "n": int(m.sum())}
        out["head_spread"] = float(np.mean(heads.max(axis=1) - heads.min(axis=1)))
    return out


def save_trait_norms(df: pd.DataFrame, train_ids: set) -> None:
    scorer = TraitScorer()
    feats = {k: [] for k in ("root_ttr", "rare_word_ratio", "mean_word_length", "fk_grade", "length_variance",
                             "subordinate_ratio", "transition_density")}
    from pipeline.stage3_traits import _TRANSITION_RE
    for essay_id, essay in zip(df["essay_id"], df["essay"]):
        if essay_id not in train_ids:
            continue
        sents = split_sentences(essay)
        lex, sen = scorer.lexical(essay), scorer.sentence(sents)
        for k in ("root_ttr", "rare_word_ratio", "mean_word_length"):
            feats[k].append(lex[k])
        for k in ("fk_grade", "length_variance", "subordinate_ratio"):
            feats[k].append(sen[k])
        feats["transition_density"].append(sum(len(_TRANSITION_RE.findall(s)) for s in sents) / max(1, len(sents)))
    norms = {k: [round(float(np.percentile(v, 5)), 4), round(float(np.percentile(v, 95)), 4)] for k, v in feats.items()}
    (MODELS_DIR / "trait_norms.json").write_text(json.dumps(norms, indent=2))
    print("Trait normalisation percentiles:", norms)


def save_prompt_stats(df: pd.DataFrame, train_ids: set) -> None:
    train = df[df["essay_id"].isin(train_ids)]
    stats = {int(p): {"mean_normalized": round(float(g["score"].mean()), 3), "n": int(len(g)),
                      "raw_range": PROMPT_RANGES[int(p)]} for p, g in train.groupby("essay_set")}
    (MODELS_DIR / "asap_prompt_stats.json").write_text(json.dumps(stats, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--qwk-weight", type=float, default=1.0)
    ap.add_argument("--trait-weight", type=float, default=1.0)
    ap.add_argument("--allow-synthetic", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    df = load_asap(allow_synthetic=args.allow_synthetic)
    split = make_split(df)
    targets = dict(zip(df["essay_id"].astype(int), df["score"]))
    trait_targets = dict(zip(df["essay_id"].astype(int),
                             df[[f"trait_{h}" for h in HEADS]].to_numpy(dtype=np.float32)))
    print("Trait-labelled essays per head:", {h: int(df[f"trait_{h}"].notna().sum()) for h in HEADS})
    print(f"ASAP-AES: {len(df):,} essays | train {len(split['train']):,} | dev {len(split['dev']):,} | "
          f"test {len(split['test']):,}")

    save_trait_norms(df, set(split["train"]))
    save_prompt_stats(df, set(split["train"]))
    graphs = build_graph_cache(df)

    model = GraphSAGEEncoder(in_dim=FEATURE_DIM)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_qwk, best_state, bad_epochs = -1.0, None, 0
    train_ids = list(split["train"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_ids)
        losses = []
        for i in range(0, len(train_ids), args.batch_size):
            chunk = train_ids[i:i + args.batch_size]
            X, A, gi, y, t = batch(graphs, chunk, targets, trait_targets)
            scores, _, _ = model(X, A, gi, len(chunk))
            mean_head = scores.mean(dim=1)
            loss = ((mean_head - y) ** 2).mean() + args.qwk_weight * (1 - soft_qwk(mean_head, y))
            loss = loss + HEAD_ANCHOR_WEIGHT * ((scores - y[:, None]) ** 2).mean()
            labelled = ~torch.isnan(t)
            if labelled.any():
                loss = loss + args.trait_weight * ((scores[labelled] - t[labelled]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        dev = evaluate(model, graphs, split["dev"], targets)
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {np.mean(losses):.4f} | Dev QWK: {dev['qwk']:.4f}",
              flush=True)
        if dev["qwk"] > best_qwk:
            best_qwk, bad_epochs = dev["qwk"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping: no dev improvement for {args.patience} epochs.")
                break

    model.load_state_dict(best_state)
    test = evaluate(model, graphs, split["test"], targets, trait_targets)
    print(f"Test QWK: {test['qwk']:.3f} | Pearson: {test['pearson']:.3f} | RMSE: {test['rmse']:.3f}")
    for head in HEADS:
        tr = test.get(f"trait_{head}")
        if tr:
            print(f"  {head:13s} vs ASAP trait (n={tr['n']}): head r={tr['pearson']:.3f} | "
                  f"mean-of-heads r={tr['pearson_vs_mean_head']:.3f}")
    print(f"  mean spread between heads: {test['head_spread']:.2f} points")
    torch.save({"model": best_state, "epoch": best_epoch, "dev_qwk": best_qwk,
                "test": {k: float(test[k]) for k in ("qwk", "pearson", "rmse")},
                "trait_test": {h: test.get(f"trait_{h}") for h in HEADS}, "trait_sources": TRAIT_SOURCES,
                "feature_dim": FEATURE_DIM, "embedder": "all-MiniLM-L6-v2"}, WEIGHTS_PATH)
    print(f"Saved {WEIGHTS_PATH.relative_to(ROOT)} (best epoch {best_epoch}, dev QWK {best_qwk:.4f})")


if __name__ == "__main__":
    main()
