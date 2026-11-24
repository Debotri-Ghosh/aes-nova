"""Stage 3 — Three-level trait scorer (lexical, sentence, discourse). Pure algebra, no neural nets.

Composite scores normalise each feature to [0, 1] between its 5th and 95th percentile on the
ASAP-AES training split (models/trait_norms.json, written by train.py), then average and scale to 0-10.
"""
import functools
import json
import math
from typing import List

import numpy as np

from pipeline.common import MODELS_DIR, cosine, phrase_regex, split_paragraphs, syllables, words

SUBORDINATORS = ["because", "although", "though", "even though", "while", "since", "if", "unless",
                 "whereas", "whenever", "wherever", "until", "after", "before", "once", "so that",
                 "in order that", "as long as"]
TRANSITIONS = ["furthermore", "in addition", "additionally", "also", "moreover", "besides", "however",
               "on the other hand", "in contrast", "nevertheless", "yet", "therefore", "thus",
               "as a result", "consequently", "hence", "for example", "for instance", "specifically",
               "in particular", "first", "second", "third", "then", "next", "finally", "subsequently",
               "in conclusion", "to summarize", "overall", "in summary", "similarly", "likewise",
               "meanwhile", "instead", "indeed", "in fact", "despite", "although"]
_SUB_RE = phrase_regex(SUBORDINATORS)
_TRANSITION_RE = phrase_regex(TRANSITIONS)

# Fallback percentiles (5th, 95th), measured on the ASAP-AES training split.
DEFAULT_NORMS = {
    "root_ttr": [4.67, 10.06], "rare_word_ratio": [0.049, 0.192], "mean_word_length": [3.60, 4.81],
    "fk_grade": [3.95, 15.65], "length_variance": [0.11, 0.74], "subordinate_ratio": [0.0, 0.667],
    "transition_density": [0.0, 0.667],
    "paragraph_drift": [0.15, 0.55],  # ASAP essays are mostly single-paragraph; this range is an estimate
}


@functools.lru_cache(maxsize=1)
def load_norms() -> dict:
    path = MODELS_DIR / "trait_norms.json"
    if path.exists():
        return {**DEFAULT_NORMS, **json.loads(path.read_text())}
    return DEFAULT_NORMS


@functools.lru_cache(maxsize=1)
def common_words() -> frozenset:
    path = MODELS_DIR / "common_words_5000.txt"
    if path.exists():
        return frozenset(path.read_text().split())
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return frozenset(ENGLISH_STOP_WORDS)


def _norm(name: str, value: float, invert: bool = False) -> float:
    lo, hi = load_norms()[name]
    x = min(1.0, max(0.0, (value - lo) / (hi - lo))) if hi > lo else 0.5
    return 1.0 - x if invert else x


def _is_rare(word: str, common: frozenset) -> bool:
    w = word.lower()
    if common is not None and len(common) > 1000:
        return w not in common
    return w not in common and len(w) > 6


class TraitScorer:
    def lexical(self, text: str) -> dict:
        ws = words(text)
        W = len(ws)
        if W == 0:
            return {"ttr": 0.0, "rare_word_ratio": 0.0, "mean_word_length": 0.0, "lexical_score": 0.0}
        lowered = [w.lower() for w in ws]
        V = len(set(lowered))
        common = common_words()
        ttr = V / W
        root_ttr = V / math.sqrt(W)  # length-corrected TTR (Guiraud) for the composite
        rare = sum(1 for w in lowered if _is_rare(w, common)) / W
        mwl = sum(len(w) for w in ws) / W
        score = 10 * np.mean([_norm("root_ttr", root_ttr), _norm("rare_word_ratio", rare),
                              _norm("mean_word_length", mwl)])
        return {"ttr": round(ttr, 4), "root_ttr": round(root_ttr, 4), "rare_word_ratio": round(rare, 4),
                "mean_word_length": round(mwl, 3), "lexical_score": round(float(score), 2)}

    def sentence(self, sentences: List[str]) -> dict:
        lengths = [len(words(s)) for s in sentences]
        lengths = [l for l in lengths if l > 0]
        if not lengths:
            return {"fk_grade": 0.0, "length_variance": 0.0, "subordinate_ratio": 0.0, "sentence_score": 0.0}
        all_words = [w for s in sentences for w in words(s)]
        n_words, n_sent = len(all_words), len(lengths)
        n_syll = sum(syllables(w) for w in all_words)
        fk = 0.39 * (n_words / n_sent) + 11.8 * (n_syll / n_words) - 15.59
        mean_len = float(np.mean(lengths))
        cv = float(np.std(lengths) / mean_len) if mean_len else 0.0
        sub_ratio = sum(1 for s in sentences if _SUB_RE.search(s)) / len(sentences)
        score = 10 * np.mean([_norm("fk_grade", fk), _norm("length_variance", cv),
                              _norm("subordinate_ratio", sub_ratio)])
        return {"fk_grade": round(fk, 2), "length_variance": round(cv, 4), "subordinate_ratio": round(sub_ratio, 4),
                "mean_sentence_length": round(mean_len, 2), "sentence_score": round(float(score), 2)}

    def discourse(self, text: str, sentences: List[str], gnn: dict, embed_fn) -> dict:
        n = max(1, len(sentences))
        density = sum(len(_TRANSITION_RE.findall(s)) for s in sentences) / n
        paragraphs = split_paragraphs(text)
        if len(paragraphs) >= 2:
            pe = embed_fn(paragraphs)
            drift = float(np.mean([1 - cosine(pe[i], pe[i + 1]) for i in range(len(pe) - 1)]))
            drift_part = _norm("paragraph_drift", drift, invert=True)
        else:
            drift, drift_part = 0.0, 0.5  # a single paragraph gives no evidence either way
        gnn_mean = np.mean([gnn["arg_clarity"], gnn["coherence"], gnn["org_structure"]]) / 10
        score = 10 * (0.6 * gnn_mean + 0.25 * _norm("transition_density", density) + 0.15 * drift_part)
        return {"transition_density": round(density, 4), "paragraph_drift": round(drift, 4),
                "paragraph_count": len(paragraphs),
                "discourse_scores": {k: gnn[k] for k in ("arg_clarity", "coherence", "org_structure")},
                "discourse_score": round(float(score), 2)}

    def per_sentence_lexical(self, sentences: List[str]) -> List[float]:
        common = common_words()
        out = []
        for s in sentences:
            ws = [w.lower() for w in words(s)]
            if not ws:
                out.append(0.0)
                continue
            out.append(sum(_is_rare(w, common) for w in ws) / len(ws) + sum(map(len, ws)) / len(ws) / 10)
        return out
