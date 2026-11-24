"""Stage 2: Rubric refinement — adapts preset rubrics to the specific
writing prompt, with optional Gemini-based enhancement."""
import copy

from src.utils.ontology import WRITING_ONTOLOGY, RUBRIC_PRESETS
from src.utils.config import CONFIG


class RubricRefiner:
    PRESETS = ("general", "academic", "creative")

    def __init__(self):
        self._llm = None
        if CONFIG.use_llm:
            try:
                import google.generativeai as genai
                genai.configure(api_key=CONFIG.gemini_api_key)
                self._llm = genai.GenerativeModel(CONFIG.gemini_model)
            except Exception:
                self._llm = None

    def _base_rubric(self, rubric_type: str) -> dict:
        rubric_type = rubric_type if rubric_type in self.PRESETS else "general"
        preset = copy.deepcopy(RUBRIC_PRESETS[rubric_type])
        preset["type"] = rubric_type
        preset["ontology_focus"] = {
            concept: WRITING_ONTOLOGY[concept] for concept in preset["focus"] if concept in WRITING_ONTOLOGY
        }
        return preset

    def _llm_enhance(self, rubric: dict, prompt: str) -> dict:
        try:
            query = (
                f"Given this writing prompt: '{prompt}', suggest adjustments (as brief text) "
                f"to this rubric's focus areas: {rubric['focus']}. Respond with a short phrase."
            )
            response = self._llm.generate_content(query)
            rubric["llm_notes"] = response.text.strip()
        except Exception:
            rubric["llm_notes"] = None
        return rubric

    def refine(self, prompt: str = "", rubric_type: str = "general") -> dict:
        rubric = self._base_rubric(rubric_type)
        rubric["prompt"] = prompt

        prompt_lower = (prompt or "").lower()
        if any(w in prompt_lower for w in ("argue", "persuade", "convince", "should")):
            rubric["weights"]["argumentation"] = min(0.4, rubric["weights"].get("argumentation", 0.2) + 0.1)
        if any(w in prompt_lower for w in ("describe", "narrate", "story", "imagine")):
            rubric["weights"]["lexical"] = min(0.4, rubric["weights"].get("lexical", 0.2) + 0.1)

        total = sum(rubric["weights"].values())
        if total > 0:
            rubric["weights"] = {k: round(v / total, 4) for k, v in rubric["weights"].items()}

        if self._llm is not None and prompt:
            rubric = self._llm_enhance(rubric, prompt)
        else:
            rubric["llm_notes"] = None

        return rubric
