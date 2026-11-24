"""Stage 5 — Position-debiased pairwise ranking against 5 anchor essays.

Every anchor is judged twice, (essay, anchor) and (anchor, essay):
  both orders pick the essay -> WIN (conf 1.0); both pick the anchor -> LOSS (conf 1.0); they disagree -> TIE (0.5).
win_rate = wins / (wins + losses) (ties excluded); s_pairwise = 2 + 8 * win_rate.

The offline "feature" judge compares length-fair quality features. When the feature margin is
below a dead zone it cannot decide and, like a position-biased LLM, falls back to the first
text shown — so the two orderings disagree and the protocol records a TIE.
"""
import functools
import json
import math
import os
import re
from typing import Callable, Optional

from pipeline.common import ROOT, split_sentences, syllables, words

ANCHORS_PATH = ROOT / "anchors" / "anchor_essays.json"
FEATURE_SCALES = {"log_words": 0.5, "mattr": 0.04, "fk_capped": 2.0}
DEAD_ZONE = 0.5


@functools.lru_cache(maxsize=1)
def load_anchors() -> tuple:
    return tuple(json.loads(ANCHORS_PATH.read_text())["anchors"])


def quality_features(text: str) -> dict:
    ws = [w.lower() for w in words(text)]
    W = len(ws)
    n_sent = max(1, len(split_sentences(text)))
    window = 25
    if W > window:
        mattr = sum(len(set(ws[i:i + window])) / window for i in range(W - window + 1)) / (W - window + 1)
    else:
        mattr = (len(set(ws)) / W) * (W / window) if W else 0.0
    fk = 0.39 * (W / n_sent) + 11.8 * (sum(syllables(w) for w in ws) / W) - 15.59 if W else 0.0
    return {"log_words": math.log(max(1, W)), "mattr": mattr, "fk_capped": max(0.0, min(14.0, fk))}


def feature_margin(a: str, b: str) -> float:
    fa, fb = quality_features(a), quality_features(b)
    return sum((fa[k] - fb[k]) / s for k, s in FEATURE_SCALES.items())


def feature_judge(first: str, second: str) -> str:
    margin = feature_margin(first, second)
    if abs(margin) < DEAD_ZONE:
        return "first"
    return "first" if margin > 0 else "second"


def make_gemini_judge(api_key: str, model_name: str = None) -> Callable[[str, str], str]:
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"))

    def judge(first: str, second: str) -> str:
        prompt = ("Compare the overall writing quality of two student essays.\n\n"
                  f"Essay A:\n{first}\n\nEssay B:\n{second}\n\nAnswer with exactly one letter: A or B.")
        answer = model.generate_content(prompt).text.strip().upper()
        if not re.match(r"^[AB]\b", answer):
            raise ValueError(f"unparseable judge answer: {answer!r}")
        return "first" if answer.startswith("A") else "second"

    return judge


class PairwiseRanker:
    def __init__(self, method: str = "feature", gemini_key: Optional[str] = None,
                 judge: Optional[Callable[[str, str], str]] = None):
        self.method = method
        self._llm_judge = None
        if judge is not None:
            self._judge = judge
            return
        if method in ("llm", "hybrid") and gemini_key:
            try:
                self._llm_judge = make_gemini_judge(gemini_key)
            except Exception:
                self._llm_judge = None
        if self._llm_judge is None:
            self.method = "feature"
        self._judge = self._dispatch

    def _dispatch(self, first: str, second: str) -> str:
        if self.method == "llm":
            try:
                return self._llm_judge(first, second)
            except Exception:
                return feature_judge(first, second)
        if self.method == "hybrid" and abs(feature_margin(first, second)) < DEAD_ZONE:
            try:
                return self._llm_judge(first, second)
            except Exception:
                pass
        return feature_judge(first, second)

    def compare_pair(self, essay: str, anchor: str) -> dict:
        order_a = "essay" if self._judge(essay, anchor) == "first" else "anchor"
        order_b = "anchor" if self._judge(anchor, essay) == "first" else "essay"
        if order_a == order_b == "essay":
            verdict, conf = "WIN", 1.0
        elif order_a == order_b == "anchor":
            verdict, conf = "LOSS", 1.0
        else:
            verdict, conf = "TIE", 0.5
        return {"order_a": order_a, "order_b": order_b, "verdict": verdict, "confidence": conf}

    def rank(self, essay: str, anchors=None) -> dict:
        anchors = anchors if anchors is not None else load_anchors()
        comparisons = []
        for anchor in anchors:
            result = self.compare_pair(essay, anchor["essay"])
            comparisons.append({"anchor_id": anchor["id"], "anchor_score": anchor["score"], **result})
        wins = sum(c["verdict"] == "WIN" for c in comparisons)
        losses = sum(c["verdict"] == "LOSS" for c in comparisons)
        ties = len(comparisons) - wins - losses
        win_rate = wins / (wins + losses) if wins + losses else 0.5
        return {
            "win_rate": round(win_rate, 4),
            "s_pairwise": round(2.0 + 8.0 * win_rate, 2),
            "confidence": round((wins + losses) / len(comparisons), 4) if comparisons else 0.0,
            "wins": wins, "losses": losses, "ties": ties,
            "comparisons": comparisons,
            "method": self.method,
        }
