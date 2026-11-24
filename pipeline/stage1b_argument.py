"""Stage 1b — Argument role tagging via priority cue phrases with a position prior."""
from typing import List

from pipeline.common import phrase_regex

ROLES = ["CLAIM", "EVIDENCE", "REBUTTAL", "CONCLUSION", "BACKGROUND"]
SCORED_ROLES = ["CLAIM", "EVIDENCE", "REBUTTAL", "CONCLUSION"]

CUE_PHRASES = {
    "CLAIM": ["I believe", "I think", "I argue", "my position", "it is clear that",
              "we should", "one must", "it is important"],
    "EVIDENCE": ["for example", "for instance", "studies show", "research indicates",
                 "according to", "data suggests", "statistics show", "in fact"],
    "REBUTTAL": ["however", "on the other hand", "although", "despite", "nevertheless",
                 "while some may argue", "critics might say", "opponents claim"],
    "CONCLUSION": ["in conclusion", "to summarize", "therefore", "thus", "in summary",
                   "to conclude", "overall", "in short", "finally"],
}
_PATTERNS = [(role, phrase_regex(phrases)) for role, phrases in CUE_PHRASES.items()]


class ArgumentTagger:
    def tag_sentence(self, sentence: str, index: int, total: int) -> dict:
        for role, pattern in _PATTERNS:
            m = pattern.search(sentence)
            if m:
                return {"sentence": sentence, "role": role, "cue_phrase": m.group(0).lower(),
                        "sentence_index": index}
        if index == 0:
            role, cue = "CLAIM", "position_prior"
        elif index == total - 1:
            role, cue = "CONCLUSION", "position_prior"
        else:
            role, cue = "BACKGROUND", "none"
        return {"sentence": sentence, "role": role, "cue_phrase": cue, "sentence_index": index}

    def tag(self, sentences: List[str]) -> dict:
        if isinstance(sentences, str):
            raise TypeError("ArgumentTagger.tag expects List[str]; split sentences first.")
        tagged = [self.tag_sentence(s, i, len(sentences)) for i, s in enumerate(sentences)]
        counts = {r: 0 for r in ROLES}
        for t in tagged:
            counts[t["role"]] += 1
        missing = [r for r in SCORED_ROLES if counts[r] == 0]
        return {
            "sentences": tagged,
            "roles": [t["role"] for t in tagged],
            **counts,
            "missing_roles": missing,
            "argumentation_score": (4 - len(missing)) / 4,
        }
