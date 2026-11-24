"""Stage 9 — Explainable feedback: gradient x input saliency over GNN sentence nodes plus templates."""
import os
from typing import List

import numpy as np

TEMPLATES = {
    "arg_clarity": {
        "low": "Your essay lacks a clear central argument. Start with a strong claim sentence.",
        "mid": "Your main argument is present but could be stated more directly; make your claim explicit early.",
        "high": "Your central argument is clear and consistently developed.",
    },
    "coherence": {
        "low": "Sentences don't flow logically. Add transition phrases between ideas.",
        "mid": "Ideas mostly connect; a few more transitions would make the reasoning easier to follow.",
        "high": "Good logical flow — ideas connect smoothly from sentence to sentence.",
    },
    "org_structure": {
        "low": "Essay structure needs work. Use clear intro/body/conclusion paragraphs.",
        "mid": "The structure is recognisable; sharpen topic sentences so each paragraph has one job.",
        "high": "Well organised, with a clear progression from introduction to conclusion.",
    },
    "lexical": {
        "low": "Expand vocabulary. Replace common words with more precise alternatives.",
        "mid": "Vocabulary is adequate; look for spots where a more precise word would add clarity.",
        "high": "Rich, precise vocabulary used appropriately.",
    },
    "sentence": {
        "low": "Vary sentence length. Mix short punchy sentences with longer complex ones.",
        "mid": "Sentence structure is serviceable; add some variety in length and clause structure.",
        "high": "Varied, fluent sentence construction.",
    },
}
LABELS = {"arg_clarity": "Argument Clarity", "coherence": "Coherence", "org_structure": "Organization",
          "lexical": "Lexical Resource", "sentence": "Sentence Quality"}
GNN_HEADS = ("arg_clarity", "coherence", "org_structure")


def _band(score: float) -> str:
    return "low" if score < 5 else ("mid" if score < 7 else "high")


def _top(sentences: List[str], weights, k: int = 3, lowest: bool = False) -> List[str]:
    if not sentences:
        return []
    order = np.argsort(weights)
    picks = order[:k] if lowest else order[::-1][:k]
    return [sentences[i] for i in sorted(picks)]


class XAIFeedbackGenerator:
    def generate(self, sentences: List[str], scores: dict, saliency: np.ndarray, per_sentence_lexical,
                 per_sentence_length, missing_roles: List[str], gemini_key: str = None) -> dict:
        feedback = {}
        for k, head in enumerate(GNN_HEADS):
            weights = saliency[:, k] if len(sentences) else []
            feedback[head] = {"score": scores[head], "feedback": TEMPLATES[head][_band(scores[head])],
                              "key_sentences": _top(sentences, weights)}
        feedback["lexical"] = {"score": scores["lexical"], "feedback": TEMPLATES["lexical"][_band(scores["lexical"])],
                               "key_sentences": _top(sentences, per_sentence_lexical,
                                                     lowest=scores["lexical"] < 5)}
        mean_len = float(np.mean(per_sentence_length)) if per_sentence_length else 0.0
        deviation = [abs(l - mean_len) for l in per_sentence_length]
        feedback["sentence"] = {"score": scores["sentence"],
                                "feedback": TEMPLATES["sentence"][_band(scores["sentence"])],
                                "key_sentences": _top(sentences, deviation)}

        ranked = sorted(feedback, key=lambda t: feedback[t]["score"])
        weakest, strongest = ranked[0], ranked[-1]
        overall = (f"Strongest area: {LABELS[strongest]} ({feedback[strongest]['score']:.1f}/10). "
                   f"Focus next on {LABELS[weakest]} ({feedback[weakest]['score']:.1f}/10): "
                   f"{feedback[weakest]['feedback']}")
        if missing_roles:
            overall += f" Your essay has no {', '.join(r.lower() for r in missing_roles)} sentence(s)."

        api_key = gemini_key or os.environ.get("GEMINI_API_KEY")
        source = "templates"
        if api_key:
            try:
                overall = self._gemini_overall(api_key, feedback, missing_roles)
                source = "gemini"
            except Exception:
                pass

        return {"trait_feedback": feedback, "overall_feedback": overall, "top_strength": LABELS[strongest],
                "top_weakness": LABELS[weakest], "missing_argument_roles": missing_roles, "source": source}

    def _gemini_overall(self, api_key, feedback, missing_roles) -> str:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"))
        summary = {t: {"score": v["score"], "note": v["feedback"]} for t, v in feedback.items()}
        prompt = ("Write 3 sentences of encouraging, specific feedback for a student essay with these trait "
                  f"scores (0-10): {summary}. Missing argument roles: {missing_roles or 'none'}.")
        return model.generate_content(prompt).text.strip()
