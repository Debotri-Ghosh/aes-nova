"""Stage 1: Grammar Error Correction annotation."""
import re


class GECAnnotator:
    """Annotates grammar errors using language_tool_python, with a regex
    heuristic fallback when LanguageTool (requires Java) is unavailable."""

    _HEURISTIC_PATTERNS = [
        (re.compile(r"\bi\b"), "style", "lowercase pronoun 'i' should be capitalized 'I'"),
        (re.compile(r"\s{2,}"), "whitespace", "multiple consecutive spaces"),
        (re.compile(r"\b(a)\s+([aeiouAEIOU]\w+)"), "grammar", "use 'an' before a vowel sound"),
        (re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE), "redundancy", "repeated word"),
        (re.compile(r"[a-z]\.[A-Z]"), "punctuation", "missing space after period"),
        (re.compile(r"\bdont\b|\bcant\b|\bwont\b|\bisnt\b|\bdoesnt\b", re.IGNORECASE), "punctuation", "missing apostrophe in contraction"),
        (re.compile(r",\s*(and|but|or)\s+(?:because|since)\b", re.IGNORECASE), "style", "awkward conjunction pairing"),
    ]

    def __init__(self):
        self._tool = None
        self._tool_available = False
        try:
            import language_tool_python
            self._tool = language_tool_python.LanguageTool("en-US")
            self._tool_available = True
        except Exception:
            self._tool_available = False

    def _heuristic_errors(self, text: str):
        errors = []
        for pattern, etype, msg in self._HEURISTIC_PATTERNS:
            for m in pattern.finditer(text):
                errors.append({"offset": m.start(), "length": len(m.group(0)), "type": etype, "message": msg})
        return errors

    def _languagetool_errors(self, text: str):
        matches = self._tool.check(text)
        errors = []
        for m in matches:
            category = getattr(m, "category", None) or "grammar"
            errors.append({
                "offset": m.offset,
                "length": m.errorLength,
                "type": str(category).lower(),
                "message": m.message,
            })
        return errors

    def annotate(self, text: str) -> dict:
        if not text or not text.strip():
            return {
                "annotated_text": text,
                "error_count": 0,
                "error_types": {},
                "gec_score": 1.0,
                "corrected_text": text,
            }

        if self._tool_available:
            try:
                errors = self._languagetool_errors(text)
            except Exception:
                errors = self._heuristic_errors(text)
        else:
            errors = self._heuristic_errors(text)

        error_types = {}
        for e in errors:
            error_types[e["type"]] = error_types.get(e["type"], 0) + 1

        word_count = max(1, len(text.split()))
        e = len(errors)
        gec_score = max(0.0, 1.0 - e / (0.05 * word_count))

        annotated_text = self._build_annotated(text, errors)
        corrected_text = self._attempt_correction(text, errors)

        return {
            "annotated_text": annotated_text,
            "error_count": e,
            "error_types": error_types,
            "gec_score": round(gec_score, 4),
            "corrected_text": corrected_text,
        }

    def _build_annotated(self, text: str, errors) -> str:
        if not errors:
            return text
        sorted_errors = sorted(errors, key=lambda x: x["offset"], reverse=True)
        annotated = text
        for err in sorted_errors:
            start = err["offset"]
            end = start + err["length"]
            if 0 <= start < end <= len(annotated):
                span = annotated[start:end]
                annotated = annotated[:start] + f"[[{span}|{err['type']}]]" + annotated[end:]
        return annotated

    def _attempt_correction(self, text: str, errors) -> str:
        if self._tool_available:
            try:
                return self._tool.correct(text)
            except Exception:
                pass
        corrected = re.sub(r"\bi\b", "I", text)
        corrected = re.sub(r"\s{2,}", " ", corrected)
        return corrected
