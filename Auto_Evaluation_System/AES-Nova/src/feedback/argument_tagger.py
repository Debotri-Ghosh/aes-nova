"""Stage 1b: Argumentation component tagging via cue-phrase matching."""
import re

COMPONENT_TYPES = ["CLAIM", "EVIDENCE", "REBUTTAL", "CONCLUSION", "BACKGROUND"]

# Ordered by priority: first matching pattern wins for a sentence.
_CUE_PATTERNS = [
    ("REBUTTAL", re.compile(
        r"\b(however|although|on the other hand|critics argue|opponents (?:claim|argue|say)|"
        r"despite|some may argue|while it is true|nevertheless|conversely|some disagree)\b", re.IGNORECASE)),
    ("CONCLUSION", re.compile(
        r"\b(in conclusion|to conclude|in summary|to summarize|overall|ultimately|"
        r"therefore,?\s+it is clear|in the end|to sum up|all things considered)\b", re.IGNORECASE)),
    ("EVIDENCE", re.compile(
        r"\b(for example|for instance|according to|studies (?:show|indicate|suggest)|"
        r"research (?:shows|indicates|suggests)|data (?:shows|indicates)|statistics show|"
        r"evidence (?:shows|suggests)|in fact|as shown by|a study by|\d{4}\b.*(?:study|report|survey))\b",
        re.IGNORECASE)),
    ("CLAIM", re.compile(
        r"\b(i believe|i argue|i think|this (?:proves|shows|demonstrates)|it is clear that|"
        r"should|must|ought to|the best way|is essential|is crucial|is important that|"
        r"we should|need to)\b", re.IGNORECASE)),
]


class ArgumentTagger:
    """Classifies sentences into argumentative components using lexical
    cue-phrase priority matching, defaulting to BACKGROUND."""

    def _classify_sentence(self, sentence: str, index: int, total: int) -> str:
        for label, pattern in _CUE_PATTERNS:
            if pattern.search(sentence):
                return label
        if index == total - 1 and total > 1:
            return "CONCLUSION"
        return "BACKGROUND"

    def tag(self, sentences) -> dict:
        if isinstance(sentences, str):
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sentences) if s.strip()]

        total = len(sentences)
        components = []
        counts = {c: 0 for c in COMPONENT_TYPES}

        for i, sent in enumerate(sentences):
            label = self._classify_sentence(sent, i, total)
            components.append({"sentence": sent, "index": i, "label": label})
            counts[label] += 1

        missing = [c for c in ("CLAIM", "EVIDENCE", "CONCLUSION") if counts[c] == 0]

        if counts["CLAIM"] > 0:
            argumentation_score = 75
            argumentation_score += min(15, counts["EVIDENCE"] * 5)
            argumentation_score -= min(20, len(missing) * 10)
        else:
            argumentation_score = 40 - min(30, len(missing) * 10)

        argumentation_score = max(0, min(100, argumentation_score))

        prefix_counts = ", ".join(f"{k}: {v}" for k, v in counts.items())
        prefix = f"[Argument structure: {prefix_counts}]"

        return {
            "components": components,
            "component_counts": counts,
            "missing": missing,
            "argumentation_score": argumentation_score,
            "prefix": prefix,
        }
