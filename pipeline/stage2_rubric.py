"""Stage 2 — Prompt-adaptive rubric over 12 traits (Gemini re-weighting, static genre presets offline)."""
import json
import os
import re

TRAITS = [
    "argument_clarity", "evidence_quality", "logical_flow", "counterargument",
    "lexical_diversity", "vocabulary_level", "word_choice", "sentence_fluency",
    "sentence_variety", "coherence", "organization", "grammar_mechanics",
]

RAW_PRESETS = {
    # As written in the paper these argumentative weights sum to 1.10; PRESETS normalises every preset to 1.
    "argumentative": {
        "argument_clarity": 0.20, "evidence_quality": 0.15, "logical_flow": 0.15, "counterargument": 0.10,
        "lexical_diversity": 0.08, "vocabulary_level": 0.07, "word_choice": 0.07, "sentence_fluency": 0.05,
        "sentence_variety": 0.05, "coherence": 0.08, "organization": 0.05, "grammar_mechanics": 0.05,
    },
    "narrative": {
        "sentence_fluency": 0.20, "word_choice": 0.15, "coherence": 0.15, "organization": 0.10,
        "sentence_variety": 0.10, "vocabulary_level": 0.08, "lexical_diversity": 0.07, "logical_flow": 0.05,
        "grammar_mechanics": 0.05, "argument_clarity": 0.02, "evidence_quality": 0.02, "counterargument": 0.01,
    },
    "source_based": {
        "evidence_quality": 0.25, "logical_flow": 0.15, "argument_clarity": 0.12, "coherence": 0.10,
        "organization": 0.08, "word_choice": 0.06, "vocabulary_level": 0.05, "sentence_fluency": 0.05,
        "grammar_mechanics": 0.05, "lexical_diversity": 0.04, "sentence_variety": 0.03, "counterargument": 0.02,
    },
    "reflective": {
        "coherence": 0.20, "sentence_fluency": 0.15, "word_choice": 0.10, "organization": 0.10,
        "logical_flow": 0.10, "argument_clarity": 0.08, "vocabulary_level": 0.07, "lexical_diversity": 0.06,
        "sentence_variety": 0.06, "grammar_mechanics": 0.05, "evidence_quality": 0.02, "counterargument": 0.01,
    },
    "default": {t: 1 / 12 for t in TRAITS},
}
PRESETS = {genre: {t: w / sum(ws.values()) for t, w in ws.items()} for genre, ws in RAW_PRESETS.items()}

# Which trait-scorer level each rubric trait is measured by (used by Stage 7's S_trait).
TRAIT_LEVEL = {
    "lexical_diversity": "lexical", "vocabulary_level": "lexical", "word_choice": "lexical",
    "sentence_fluency": "sentence", "sentence_variety": "sentence",
    "argument_clarity": "discourse", "evidence_quality": "discourse", "logical_flow": "discourse",
    "counterargument": "discourse", "coherence": "discourse", "organization": "discourse",
    "grammar_mechanics": "grammar",
}

ASAP_GENRES = {1: "argumentative", 2: "argumentative", 3: "source_based", 4: "source_based",
               5: "source_based", 6: "source_based", 7: "narrative", 8: "narrative"}

_GENRE_CUES = [
    ("source_based", r"\b(article|passage|excerpt|the author|the text|according to|source|story's)\b"),
    ("narrative", r"\b(tell a (true )?story|narrat|a time when|write a story|describe an experience)\b"),
    ("reflective", r"\b(reflect|what you learned|your own experience|personal growth)\b"),
    ("argumentative", r"\b(opinion|argue|persuade|convince|should|agree|position|discuss|impact|effects?)\b"),
]


def detect_genre(prompt: str = "", prompt_id: int = None) -> str:
    if prompt_id in ASAP_GENRES:
        return ASAP_GENRES[prompt_id]
    for genre, pattern in _GENRE_CUES:
        if prompt and re.search(pattern, prompt, re.IGNORECASE):
            return genre
    return "default"


def level_weights(weights: dict) -> dict:
    levels = {"lexical": 0.0, "sentence": 0.0, "discourse": 0.0, "grammar": 0.0}
    for trait, w in weights.items():
        levels[TRAIT_LEVEL[trait]] += w
    total = sum(levels.values()) or 1.0
    return {k: v / total for k, v in levels.items()}


class RubricAgent:
    def __init__(self, gemini_model: str = None):
        self.gemini_model = gemini_model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

    def _gemini_weights(self, prompt: str, api_key: str, base: dict):
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(self.gemini_model)
        request = (
            "You are calibrating an essay-scoring rubric. Writing prompt:\n"
            f"\"{prompt}\"\n\nReturn ONLY a JSON object mapping each of these 12 traits to a non-negative "
            f"weight, weights summing to 1: {', '.join(TRAITS)}.\nStarting point: {json.dumps(base)}"
        )
        text = model.generate_content(request).text
        data = json.loads(re.search(r"\{.*\}", text, re.DOTALL).group(0))
        weights = {t: max(0.0, float(data[t])) for t in TRAITS}
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("Gemini returned all-zero weights")
        return {t: w / total for t, w in weights.items()}

    def get_rubric(self, prompt: str = "", prompt_id: int = None, gemini_key: str = None, genre: str = None) -> dict:
        genre = genre if genre in PRESETS else detect_genre(prompt, prompt_id)
        weights = dict(PRESETS[genre])
        source = "static_preset"
        api_key = gemini_key or os.environ.get("GEMINI_API_KEY")
        if api_key and prompt:
            try:
                weights = self._gemini_weights(prompt, api_key, weights)
                source = "gemini"
            except Exception:
                source = "static_preset (gemini failed)"
        return {"genre": genre, "weights": weights, "level_weights": level_weights(weights), "source": source}
