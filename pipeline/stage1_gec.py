"""Stage 1 — Grammar Error Correction annotation.

S_GEC = max(0, 1 - e / (0.05 * W)); the score reaches 0 at 5 errors per 100 words.
"""
import re
import threading

from pipeline.common import clean_text, words

# Rules that fire on ASAP anonymisation tokens or pure whitespace rather than real errors.
_IGNORED_RULES = {"WHITESPACE_RULE", "COMMA_PARENTHESIS_WHITESPACE"}

_HEURISTICS = [
    ("LOWERCASE_I", re.compile(r"\bi\b"), "Pronoun 'I' should be capitalised.", "TYPOGRAPHY"),
    ("A_VS_AN", re.compile(r"\ba\s+[aeiou]\w*", re.IGNORECASE), "Use 'an' before a vowel sound.", "GRAMMAR"),
    ("REPEATED_WORD", re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE), "Repeated word.", "REDUNDANCY"),
    ("MISSING_SPACE", re.compile(r"[a-z][.,][A-Za-z]"), "Missing space after punctuation.", "TYPOGRAPHY"),
    ("CONTRACTION", re.compile(r"\b(dont|cant|wont|isnt|doesnt|didnt|im|ive)\b", re.IGNORECASE),
     "Missing apostrophe in contraction.", "TYPOS"),
    ("SENTENCE_START", re.compile(r"(?:^|[.!?]\s+)[a-z]"), "Sentence should start with a capital letter.", "CASING"),
]


class GECAnnotator:
    _tool = None
    _tool_failed = False
    _lock = threading.Lock()

    @classmethod
    def _get_tool(cls):
        with cls._lock:
            if cls._tool is None and not cls._tool_failed:
                try:
                    import language_tool_python
                    cls._tool = language_tool_python.LanguageTool("en-US")
                except Exception:
                    cls._tool_failed = True
            return cls._tool

    @property
    def method(self) -> str:
        return "languagetool" if self._get_tool() is not None else "heuristic"

    def _languagetool_errors(self, tool, text):
        errors = []
        for m in tool.check(text):
            rule_id = getattr(m, "rule_id", None) or getattr(m, "ruleId", "")
            if rule_id in _IGNORED_RULES:
                continue
            offset = m.offset
            length = getattr(m, "error_length", None) or getattr(m, "errorLength", 0)
            errors.append({
                "message": m.message,
                "offset": offset,
                "length": length,
                "rule_id": rule_id,
                "category": str(getattr(m, "category", "GRAMMAR")),
            })
        return errors

    def _heuristic_errors(self, text):
        errors = []
        for rule_id, pattern, message, category in _HEURISTICS:
            for m in pattern.finditer(text):
                errors.append({"message": message, "offset": m.start(), "length": len(m.group(0)),
                               "rule_id": rule_id, "category": category})
        return errors

    def annotate(self, essay_text: str) -> dict:
        text = clean_text(essay_text)
        W = len(words(text))
        tool = self._get_tool()
        method = "heuristic"
        errors = []
        if text.strip():
            if tool is not None:
                try:
                    errors = self._languagetool_errors(tool, text)
                    method = "languagetool"
                except Exception:
                    errors = self._heuristic_errors(text)
            else:
                errors = self._heuristic_errors(text)

        e = len(errors)
        s_gec = max(0.0, 1.0 - e / (0.05 * W)) if W else 0.0
        categories = {}
        for err in errors:
            categories[err["category"]] = categories.get(err["category"], 0) + 1

        return {
            "error_count": e,
            "word_count": W,
            "s_gec": round(s_gec, 4),
            "errors": errors,
            "error_categories": categories,
            "method": method,
        }
