"""Stage 5b — Word Mover's Distance to anchors (GloVe-100) and STS prompt adherence (MiniLM).

WMD is the optimal-transport cost (POT's exact EMD) between the essays' normalised bag-of-words
distributions, with Euclidean distances between unit-normalised GloVe vectors (gensim's norm=True).
wmd_score = 10 / (1 + min_wmd).
"""
import functools
import gzip
import threading

import numpy as np

from pipeline.common import MODELS_DIR, cosine, embed, words
from pipeline.stage5_pairwise import load_anchors

GLOVE_DIR = MODELS_DIR / "glove"
GLOVE_GZ = GLOVE_DIR / "glove-wiki-gigaword-100.gz"
GLOVE_NPY = GLOVE_DIR / "glove100.npy"
GLOVE_VOCAB = GLOVE_DIR / "glove100.vocab.txt"

BANDS = [("1-3", 0.0, 0.40), ("3-5", 0.40, 0.60), ("5-6", 0.60, 0.75), ("6-8", 0.75, 0.85), ("8-10", 0.85, 1.01)]
BAND_TEMPERATURE = 0.05


def build_glove_cache() -> None:
    """Convert the word2vec-format .gz into a memory-mappable .npy + vocab file (one-time)."""
    vocab, vectors = [], []
    with gzip.open(GLOVE_GZ, "rt", encoding="utf-8") as f:
        next(f)  # header: "400000 100"
        for line in f:
            parts = line.rstrip().split(" ")
            vocab.append(parts[0])
            vectors.append(np.asarray(parts[1:], dtype=np.float32))
    mat = np.vstack(vectors)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True).clip(min=1e-8)
    np.save(GLOVE_NPY, mat)
    GLOVE_VOCAB.write_text("\n".join(vocab))


_glove_lock = threading.Lock()


@functools.lru_cache(maxsize=1)
def _load_glove():
    with _glove_lock:
        try:
            if not GLOVE_NPY.exists() and GLOVE_GZ.exists():
                build_glove_cache()
            if not GLOVE_NPY.exists():
                return None
            vocab = GLOVE_VOCAB.read_text().split("\n")
            return {w: i for i, w in enumerate(vocab)}, np.load(GLOVE_NPY, mmap_mode="r")
        except Exception:
            return None


def glove_available() -> bool:
    return _load_glove() is not None


@functools.lru_cache(maxsize=1)
def _stopwords() -> frozenset:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return frozenset(ENGLISH_STOP_WORDS)


def _nbow(text: str, index: dict):
    counts = {}
    for w in words(text.lower()):
        if w not in _stopwords() and w in index:
            counts[w] = counts.get(w, 0) + 1
    return counts


def wmd(text_a: str, text_b: str) -> float:
    import ot
    index, vectors = _load_glove()
    a, b = _nbow(text_a, index), _nbow(text_b, index)
    if not a or not b:
        return float("inf")
    va = np.asarray(vectors[[index[w] for w in a]], dtype=np.float64)
    vb = np.asarray(vectors[[index[w] for w in b]], dtype=np.float64)
    wa = np.array(list(a.values()), dtype=np.float64)
    wb = np.array(list(b.values()), dtype=np.float64)
    cost = np.sqrt(np.maximum(0.0, ((va[:, None, :] - vb[None, :, :]) ** 2).sum(-1)))
    return float(ot.emd2(wa / wa.sum(), wb / wb.sum(), cost))


def sts_band(similarity: float) -> str:
    for name, lo, hi in BANDS:
        if lo <= similarity < hi:
            return name
    return BANDS[0][0]


def band_probabilities(similarity: float) -> dict:
    centres = np.array([(lo + min(hi, 1.0)) / 2 for _, lo, hi in BANDS])
    logits = -np.abs(similarity - centres) / BAND_TEMPERATURE
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return {name: round(float(v) * 100, 1) for (name, _, _), v in zip(BANDS, p)}


class SemanticSimilarityScorer:
    def score(self, essay: str, prompt: str = "", anchors=None) -> dict:
        anchors = anchors if anchors is not None else load_anchors()
        if glove_available():
            method = "wmd_glove100"
            distances = {a["id"]: wmd(essay, a["essay"]) for a in anchors}
        else:
            method = "sts_fallback"  # 1 - cosine of MiniLM embeddings when GloVe is unavailable
            vecs = embed([essay] + [a["essay"] for a in anchors])
            distances = {a["id"]: 1 - cosine(vecs[0], vecs[i + 1]) for i, a in enumerate(anchors)}
        closest = min(distances, key=distances.get)
        min_d = distances[closest]
        wmd_score = 10.0 / (1.0 + min_d) if np.isfinite(min_d) else 0.0

        result = {
            "wmd_score": round(wmd_score, 2),
            "anchor_closest": closest,
            "anchor_distance": round(min_d, 4) if np.isfinite(min_d) else None,
            "anchor_distances": {k: (round(v, 4) if np.isfinite(v) else None) for k, v in distances.items()},
            "method": method,
            "adherence_pct": None, "sts_band": None, "band_probs": None,
        }
        if prompt and prompt.strip():
            pe = embed([essay, prompt])
            sim = max(0.0, cosine(pe[0], pe[1]))
            result.update({"adherence_pct": round(sim * 100, 1), "sts_band": sts_band(sim),
                           "band_probs": band_probabilities(sim)})
        return result
