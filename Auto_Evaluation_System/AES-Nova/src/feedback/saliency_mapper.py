"""Stage 9: Projects GNN node-level signal back onto sentences to produce
a ranked sentence-importance (saliency) map."""
import numpy as np


class SaliencyMapper:
    def map(self, X: np.ndarray, sentences: list, A: np.ndarray = None) -> dict:
        n = len(sentences)
        if n == 0 or X.shape[0] == 0:
            return {"ranked_sentences": [], "scores": []}

        # Activation proxy: L2 norm of each node's feature vector, boosted
        # by in-degree (how much discourse structure references it).
        norms = np.linalg.norm(X, axis=1)
        if A is not None and A.shape[0] == n:
            in_degree = A.sum(axis=0)
        else:
            in_degree = np.zeros(n)

        raw = norms + in_degree
        if raw.max() > 0:
            normalized = raw / raw.max()
        else:
            normalized = raw

        scored = [
            {"index": i, "sentence": sentences[i], "saliency": round(float(normalized[i]), 4)}
            for i in range(n)
        ]
        ranked = sorted(scored, key=lambda x: x["saliency"], reverse=True)

        return {"ranked_sentences": ranked, "scores": [s["saliency"] for s in scored]}
