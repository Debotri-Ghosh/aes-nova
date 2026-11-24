"""Stage 7 — Holistic aggregation (Eq. 6) and RTS confidence-weighted candidate fusion (Eq. 5).

S = 0.30*S_disc + 0.25*S_trait + 0.20*S_pair + 0.15*S_sem + 0.10*S_xfer
S_fused = sum(c_k * s_k) / sum(c_k)
"""
import functools
import json

from pipeline.common import MODELS_DIR

WEIGHTS = {"s_disc": 0.30, "s_trait": 0.25, "s_pair": 0.20, "s_sem": 0.15, "s_xfer": 0.10}  # paper, Eq. 6
FITTED_WEIGHTS_PATH = MODELS_DIR / "holistic_weights.json"
PROMPT_SPECIFIC = ("s_pair", "s_sem")
TRAIT_WEIGHTED_CONFIDENCE = 0.75


@functools.lru_cache(maxsize=1)
def active_weights() -> tuple:
    """Dev-split-fitted weights (scripts/fit_weights.py) when present, otherwise the paper's."""
    if FITTED_WEIGHTS_PATH.exists():
        return json.loads(FITTED_WEIGHTS_PATH.read_text())["weights"], "fitted_dev_split"
    return dict(WEIGHTS), "paper"


def grade(score: float) -> str:
    if score >= 9:
        return "A"
    if score >= 7:
        return "B"
    if score >= 5:
        return "C"
    if score >= 3:
        return "D"
    return "F"


def effective_weights(prompt_specific_multiplier: float = 1.0, base: dict = None) -> dict:
    base = base if base is not None else active_weights()[0]
    w = {k: v * (prompt_specific_multiplier if k in PROMPT_SPECIFIC else 1.0) for k, v in base.items()}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


def s_trait(traits: dict, level_weights: dict, s_gec: float) -> float:
    return (level_weights["lexical"] * traits["lexical_score"]
            + level_weights["sentence"] * traits["sentence_score"]
            + level_weights["discourse"] * traits["discourse_score"]
            + level_weights["grammar"] * 10 * s_gec)


def rts_fuse(candidates: dict) -> float:
    total_c = sum(c["confidence"] for c in candidates.values())
    if total_c == 0:
        return sum(c["score"] for c in candidates.values()) / len(candidates)
    return sum(c["score"] * c["confidence"] for c in candidates.values()) / total_c


class HolisticScorer:
    def aggregate(self, components: dict, prompt_specific_multiplier: float = 1.0) -> dict:
        weights = effective_weights(prompt_specific_multiplier)
        s = sum(weights[k] * components[k] for k in WEIGHTS)
        s = min(10.0, max(1.0, s))
        return {"final_score": round(s, 2), "grade": grade(s), "weights": weights,
                "weights_source": active_weights()[1],
                "component_scores": {k: round(v, 2) for k, v in components.items()}}

    def fuse(self, s_trait_score: float, pairwise: dict, holistic_score: float, ci_width: float) -> dict:
        candidates = {
            "trait_weighted": {"score": round(s_trait_score, 2), "confidence": TRAIT_WEIGHTED_CONFIDENCE},
            "pairwise": {"score": pairwise["s_pairwise"], "confidence": pairwise["confidence"]},
            "holistic": {"score": round(holistic_score, 2), "confidence": round(1 / (1 + ci_width), 4)},
        }
        return {"rts_candidates": candidates, "s_fused": round(rts_fuse(candidates), 2)}
