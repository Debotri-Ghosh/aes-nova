"""Stage 6: Knowledge transfer — compares the given prompt to reference
ASAP-AES prompts to estimate how well established scoring rubrics transfer."""
import re

import numpy as np

# Compact representative set of ASAP-AES reference prompt topics.
ASAP_REFERENCE_PROMPTS = {
    "asap_1": "Write a letter to your local newspaper about effects computers have on people.",
    "asap_2": "Write a persuasive essay about censorship in libraries.",
    "asap_3": "Write a response about the role of setting in a story.",
    "asap_4": "Write a response about why an author ends a story a certain way.",
    "asap_5": "Describe the mood created by a memoir excerpt and explain how the author establishes it.",
    "asap_6": "Explain how the author conveys the obstacles builders faced constructing the Empire State Building.",
    "asap_7": "Write a story about patience.",
    "asap_8": "Write about laughter and its effects on people.",
    "ai_it": "Discuss the impact of AI on the IT sector.",
}


class KnowledgeTransfer:
    def __init__(self, embedder=None):
        self._embedder = embedder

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

    def compute(self, prompt: str) -> dict:
        if not prompt:
            return {"transfer_score": 5.0, "confidence": 0.3, "prompt_match": None}

        texts = [prompt] + list(ASAP_REFERENCE_PROMPTS.values())
        vecs = self._embed(texts)
        prompt_vec = vecs[0]

        sims = {}
        for i, key in enumerate(ASAP_REFERENCE_PROMPTS.keys()):
            dim = min(len(prompt_vec), len(vecs[i + 1]))
            sims[key] = self._cosine(prompt_vec[:dim], vecs[i + 1][:dim])

        best_match = max(sims, key=sims.get)
        best_sim = sims[best_match]

        transfer_score = round(max(1.0, min(10.0, 5.0 + best_sim * 5.0)), 2)
        confidence = round(max(0.0, min(1.0, best_sim)), 4)

        return {
            "transfer_score": transfer_score,
            "confidence": confidence,
            "prompt_match": best_match,
            "similarity": round(best_sim, 4),
        }
