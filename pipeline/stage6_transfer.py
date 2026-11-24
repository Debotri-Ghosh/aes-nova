"""Stage 6 — Cross-prompt transfer against the 8 ASAP-AES prompts.

transfer_confidence = max cosine similarity to an ASAP prompt. Below 0.3 the prompt-specific
stages (5, 5b) are down-weighted in proportion. S_xfer shrinks the essay's core score toward the
closest ASAP prompt's mean normalised score by (1 - transfer_confidence).
"""
import functools
import json

import numpy as np

from pipeline.common import MODELS_DIR, cosine, embed

# Condensed versions of the eight ASAP-AES writing prompts.
ASAP_PROMPTS = {
    1: "Write a letter to your local newspaper stating your opinion on the effects computers have on people.",
    2: "Write a persuasive essay about whether offensive books, music, movies and magazines should be "
       "censored and removed from library shelves.",
    3: "Explain how the features of the setting affect the cyclist in the story 'Rough Road Ahead'.",
    4: "Explain why the author concludes the story 'Winter Hibiscus' with the paragraph about the geese "
       "and the hibiscus.",
    5: "Describe the mood created by the author in the memoir 'Narciso Rodriguez' and support it with examples.",
    6: "Describe the obstacles the builders of the Empire State Building faced in allowing dirigibles to dock there.",
    7: "Write a story about a time when you were patient, or when someone you know was patient.",
    8: "Tell a true story in which laughter was one element or part.",
}
PROMPT_RANGES = {1: (2, 12), 2: (1, 6), 3: (0, 3), 4: (0, 3), 5: (0, 4), 6: (0, 4), 7: (0, 30), 8: (0, 60)}
LOW_TRANSFER = 0.3
DEFAULT_PROMPT_MEAN = 5.5


@functools.lru_cache(maxsize=1)
def _prompt_embeddings():
    return embed(list(ASAP_PROMPTS.values()))


@functools.lru_cache(maxsize=1)
def prompt_means() -> dict:
    path = MODELS_DIR / "asap_prompt_stats.json"
    if path.exists():
        return {int(k): v["mean_normalized"] for k, v in json.loads(path.read_text()).items()}
    return {k: DEFAULT_PROMPT_MEAN for k in ASAP_PROMPTS}


class CrossPromptTransfer:
    def compute(self, prompt: str = "", prompt_id: int = None) -> dict:
        if prompt_id in ASAP_PROMPTS:
            sims = {k: (1.0 if k == prompt_id else 0.0) for k in ASAP_PROMPTS}
            if prompt:
                pe = embed([prompt])[0]
                sims = {k: round(cosine(pe, e), 4) for k, e in zip(ASAP_PROMPTS, _prompt_embeddings())}
            confidence, closest = 1.0, prompt_id
        elif prompt and prompt.strip():
            pe = embed([prompt])[0]
            sims = {k: round(cosine(pe, e), 4) for k, e in zip(ASAP_PROMPTS, _prompt_embeddings())}
            closest = max(sims, key=sims.get)
            confidence = float(np.clip(sims[closest], 0.0, 1.0))
        else:
            # No prompt text: nothing indicates an unfamiliar prompt, so keep calibrated weights.
            sims, closest, confidence = {}, None, 0.5

        multiplier = 1.0 if confidence >= LOW_TRANSFER else confidence / LOW_TRANSFER
        return {
            "transfer_confidence": round(confidence, 4),
            "closest_prompt_id": closest,
            "prompt_similarities": sims,
            "prompt_specific_weight_multiplier": round(multiplier, 4),
        }

    def s_xfer(self, transfer: dict, s_core: float) -> float:
        c = transfer["transfer_confidence"]
        mu = prompt_means().get(transfer["closest_prompt_id"], DEFAULT_PROMPT_MEAN)
        return round(c * s_core + (1 - c) * mu, 2)


def normalize_asap(raw: float, prompt_id: int) -> float:
    lo, hi = PROMPT_RANGES[prompt_id]
    return 1 + 9 * (raw - lo) / (hi - lo)
