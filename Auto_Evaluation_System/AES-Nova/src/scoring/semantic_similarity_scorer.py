"""Stage 5b: Semantic similarity analysis — WMD vs anchors, STS rubric-band
heatmap, prompt adherence, and human-vs-machine comparison."""
import re

import numpy as np

from src.utils.config import CONFIG
from src.scoring.pairwise_ranker import ANCHOR_ESSAYS

BANDS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]


class SemanticSimilarityScorer:
    def __init__(self, embedder=None):
        self._embedder = embedder
        self._glove = None
        self._wmd_model = None
        self._load_glove()

    def _load_glove(self):
        import os
        path = CONFIG.glove_path
        if path and os.path.exists(path):
            try:
                from gensim.models import KeyedVectors
                self._glove = KeyedVectors.load_word2vec_format(path, binary=False, no_header=True)
            except Exception:
                self._glove = None

    def _embed(self, texts):
        if self._embedder is not None:
            try:
                return np.asarray(self._embedder.encode(texts))
            except Exception:
                pass
        vocab = {}
        for t in texts:
            for w in re.findall(r"[a-z']+", t.lower()):
                vocab.setdefault(w, len(vocab))
        dim = max(1, len(vocab))
        mat = np.zeros((len(texts), dim))
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z']+", t.lower()):
                mat[i, vocab[w]] += 1.0
        return mat

    def _cosine(self, a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _wmd_distance(self, essay: str, anchor: str) -> float:
        tokens_a = re.findall(r"[a-z']+", essay.lower())
        tokens_b = re.findall(r"[a-z']+", anchor.lower())
        if self._glove is not None:
            try:
                return float(self._glove.wmdistance(tokens_a, tokens_b))
            except Exception:
                pass
        # Fallback: Jaccard-distance proxy scaled to a WMD-like small range.
        set_a, set_b = set(tokens_a), set(tokens_b)
        if not set_a or not set_b:
            return 1.0
        jaccard = len(set_a & set_b) / len(set_a | set_b)
        return round(0.2 * (1 - jaccard), 4)

    def _wmd_section(self, essay: str, anchors: dict) -> dict:
        distances = {}
        for anchor_id, anchor in anchors.items():
            distances[anchor_id] = round(self._wmd_distance(essay, anchor["text"]), 4)

        closest = min(distances, key=distances.get)
        min_d, max_d = min(distances.values()), max(distances.values())
        spread = max_d - min_d if max_d > min_d else 1.0
        normalized = 1 - (distances[closest] - min_d) / spread
        wmd_score = round(max(1.0, min(10.0, 5.0 + normalized * 5.0)), 2)

        return {
            "distances": distances,
            "closest_anchor": closest,
            "wmd_score": wmd_score,
        }

    def _sts_band_heatmap(self, essay: str, anchors: dict) -> dict:
        essay_vec = self._embed([essay])[0]
        band_scores = {f"{lo}-{hi}": [] for lo, hi in BANDS}

        for anchor_id, anchor in anchors.items():
            anchor_vec = self._embed([anchor["text"]])[0]
            dim = min(len(essay_vec), len(anchor_vec))
            sim = self._cosine(essay_vec[:dim], anchor_vec[:dim])
            score = anchor["score"]
            for lo, hi in BANDS:
                if lo <= score <= hi:
                    band_scores[f"{lo}-{hi}"].append(sim)
                    break

        total_sim = sum(sum(v) for v in band_scores.values()) or 1.0
        distribution = {band: round(100 * sum(sims) / total_sim, 1) for band, sims in band_scores.items()}

        predicted_band = max(distribution, key=distribution.get)
        confidence = distribution[predicted_band]

        return {
            "distribution": distribution,
            "predicted_band": predicted_band,
            "confidence": round(confidence, 1),
        }

    def _prompt_adherence(self, essay: str, prompt: str) -> float:
        if not prompt:
            return 0.5
        vecs = self._embed([essay, prompt])
        sim = self._cosine(vecs[0], vecs[1])
        return round(max(0.0, min(1.0, (sim + 1) / 2 if sim < 0 else sim)), 4)

    def compare_human_machine(self, human_score: float, machine_score: float) -> dict:
        gap = abs(human_score - machine_score)
        if gap <= 1.0:
            agreement = "HIGH"
        elif gap <= 2.0:
            agreement = "MEDIUM"
        else:
            agreement = "LOW"
        return {
            "human_score": human_score,
            "machine_score": machine_score,
            "gap": round(gap, 2),
            "agreement": agreement,
        }

    def score(self, essay: str, prompt: str = "", anchors: dict = None, human_score: float = None) -> dict:
        anchors = anchors or ANCHOR_ESSAYS
        result = {
            "wmd": self._wmd_section(essay, anchors),
            "sts_band_heatmap": self._sts_band_heatmap(essay, anchors),
            "prompt_adherence": self._prompt_adherence(essay, prompt),
        }
        if human_score is not None:
            result["human_vs_machine"] = self.compare_human_machine(human_score, result["wmd"]["wmd_score"])
        return result
