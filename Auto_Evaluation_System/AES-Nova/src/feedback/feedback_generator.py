"""Stage 9 continued: generates natural-language feedback per trait, with
an LLM mode (Gemini) and a heuristic template-based fallback."""
from src.utils.config import CONFIG

_TEMPLATES = {
    "lexical": {
        "strength": "The essay demonstrates {adj} vocabulary range (TTR={ttr:.2f}).",
        "improvement": "Consider incorporating more varied or precise word choices to strengthen lexical diversity.",
    },
    "sentence": {
        "strength": "Sentence construction is {adj}, with {complex_ratio:.0%} complex sentences.",
        "improvement": "Try varying sentence length and structure further to improve readability and flow.",
    },
    "discourse": {
        "strength": "Paragraphs are {adj} organized with clear transitions.",
        "improvement": "Add more explicit transition markers between paragraphs to strengthen discourse coherence.",
    },
}


class FeedbackGenerator:
    def __init__(self):
        self._llm = None
        if CONFIG.use_llm:
            try:
                import google.generativeai as genai
                genai.configure(api_key=CONFIG.gemini_api_key)
                self._llm = genai.GenerativeModel(CONFIG.gemini_model)
            except Exception:
                self._llm = None

    def _heuristic_feedback(self, trait_vector: dict, gec: dict, arg: dict) -> dict:
        feedback_per_trait = {}
        strengths = []
        improvements = []

        lexical_score = trait_vector.get("lexical", {}).get("scaled_score", 5.0)
        lexical_sub = trait_vector.get("lexical", {}).get("sub_scores", {})
        adj = "strong" if lexical_score >= 7 else "moderate" if lexical_score >= 4 else "limited"
        fb = _TEMPLATES["lexical"]["strength"].format(adj=adj, ttr=lexical_sub.get("ttr", 0.0))
        feedback_per_trait["lexical"] = {"strength": fb, "improvement": _TEMPLATES["lexical"]["improvement"]}
        (strengths if lexical_score >= 6 else improvements).append(fb if lexical_score >= 6 else _TEMPLATES["lexical"]["improvement"])

        sent_score = trait_vector.get("sentence", {}).get("scaled_score", 5.0)
        sent_sub = trait_vector.get("sentence", {}).get("sub_scores", {})
        adj2 = "well-varied" if sent_score >= 7 else "adequate" if sent_score >= 4 else "repetitive"
        fb2 = _TEMPLATES["sentence"]["strength"].format(adj=adj2, complex_ratio=sent_sub.get("complex_sentence_ratio", 0.0))
        feedback_per_trait["sentence"] = {"strength": fb2, "improvement": _TEMPLATES["sentence"]["improvement"]}
        (strengths if sent_score >= 6 else improvements).append(fb2 if sent_score >= 6 else _TEMPLATES["sentence"]["improvement"])

        disc_score = trait_vector.get("discourse", {}).get("scaled_score", 5.0)
        adj3 = "clearly" if disc_score >= 7 else "reasonably" if disc_score >= 4 else "loosely"
        fb3 = _TEMPLATES["discourse"]["strength"].format(adj=adj3)
        feedback_per_trait["discourse"] = {"strength": fb3, "improvement": _TEMPLATES["discourse"]["improvement"]}
        (strengths if disc_score >= 6 else improvements).append(fb3 if disc_score >= 6 else _TEMPLATES["discourse"]["improvement"])

        if gec and gec.get("error_count", 0) > 0:
            improvements.append(f"Address {gec['error_count']} grammar/style issue(s) found in the text.")
        if arg and arg.get("missing"):
            improvements.append(f"Argument structure is missing: {', '.join(arg['missing'])}.")
        elif arg:
            strengths.append("All key argumentative components (claim, evidence, conclusion) are present.")

        summary = (
            f"Overall, the essay shows {len(strengths)} notable strength(s) and "
            f"{len(improvements)} area(s) for improvement across lexical, sentence, and discourse dimensions."
        )

        return {
            "feedback_per_trait": feedback_per_trait,
            "feedback_summary": summary,
            "strengths": strengths,
            "improvements": improvements,
        }

    def _llm_feedback(self, trait_vector: dict, gec: dict, arg: dict) -> dict:
        try:
            prompt = (
                f"Given these essay trait scores (0-10): {trait_vector}, grammar errors: "
                f"{gec.get('error_count', 0)}, and missing argument components: {arg.get('missing', [])}, "
                f"write a brief (3-sentence) feedback summary for the student."
            )
            response = self._llm.generate_content(prompt)
            base = self._heuristic_feedback(trait_vector, gec, arg)
            base["feedback_summary"] = response.text.strip()
            return base
        except Exception:
            return self._heuristic_feedback(trait_vector, gec, arg)

    def generate(self, trait_vector: dict, gec: dict, arg: dict) -> dict:
        if self._llm is not None:
            return self._llm_feedback(trait_vector, gec, arg)
        return self._heuristic_feedback(trait_vector, gec, arg)
