"""Stage 3: Multi-level trait decomposition — lexical, sentence, discourse."""
import re
import math
from collections import Counter

_COMMON_WORDS = set("""the a an and or but is are was were be been being of to in on at for with
as by from this that these those it its he she they we you i his her their our your not no
have has had do does did will would can could should may might must so if then than
""".split())

_TRANSITION_MARKERS = {
    "however", "therefore", "moreover", "furthermore", "consequently", "additionally",
    "nevertheless", "thus", "hence", "meanwhile", "similarly", "conversely", "finally",
    "first", "second", "third", "next", "then", "also", "in addition", "for example",
    "in conclusion", "in contrast", "as a result", "on the other hand",
}
_MARKER_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(m) for m in _TRANSITION_MARKERS), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _split_paragraphs(text: str):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return paras if paras else [text]


def _syllable_count(word: str) -> int:
    word = word.lower()
    word = re.sub(r"[^a-z]", "", word)
    if not word:
        return 1
    vowels = "aeiouy"
    count = 0
    prev_was_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_was_vowel:
            count += 1
        prev_was_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


class TraitScorer:
    def _lexical(self, words):
        W = len(words)
        unique = set(w.lower() for w in words)
        V = len(unique)
        ttr = V / W if W else 0.0
        rare = [w for w in unique if w.lower() not in _COMMON_WORDS and len(w) > 6]
        rare_ratio = len(rare) / V if V else 0.0
        avg_len = sum(len(w) for w in words) / W if W else 0.0

        sub_scores = {"ttr": round(ttr, 4), "rare_word_ratio": round(rare_ratio, 4), "avg_word_length": round(avg_len, 2)}
        raw = ttr * 6 + rare_ratio * 3 + min(1.0, avg_len / 7) * 1
        scaled = max(1.0, min(10.0, raw * 1.0 + 1))
        justification = (
            f"Essay uses {W} words ({V} unique; TTR={ttr:.2f}); "
            f"rare-word ratio {rare_ratio:.2f}; avg word length {avg_len:.1f} chars."
        )
        return {"scaled_score": round(scaled, 2), "sub_scores": sub_scores, "justification": justification}

    def _sentence(self, sentences, words):
        n_sent = len(sentences)
        n_words = len(words)
        n_syll = sum(_syllable_count(w) for w in words)
        if n_sent == 0 or n_words == 0:
            fk_grade = 0.0
        else:
            fk_grade = 0.39 * (n_words / n_sent) + 11.8 * (n_syll / n_words) - 15.59

        lengths = [len(_split_words(s)) for s in sentences] or [0]
        mean_len = sum(lengths) / len(lengths)
        variance = sum((l - mean_len) ** 2 for l in lengths) / len(lengths)

        complex_count = sum(1 for s in sentences if len(re.findall(r",|;|\b(because|although|while|which|who|that)\b", s, re.IGNORECASE)) >= 1)
        complex_ratio = complex_count / n_sent if n_sent else 0.0

        sub_scores = {
            "flesch_kincaid_grade": round(fk_grade, 2),
            "sentence_length_variance": round(variance, 2),
            "complex_sentence_ratio": round(complex_ratio, 4),
            "avg_sentence_length": round(mean_len, 2),
        }
        target_grade = 10.0
        grade_component = max(0.0, 10 - abs(fk_grade - target_grade) * 0.5)
        variety_component = min(10.0, math.sqrt(variance))
        scaled = max(1.0, min(10.0, grade_component * 0.5 + variety_component * 0.3 + complex_ratio * 10 * 0.2))
        justification = (
            f"{n_sent} sentences; avg length {mean_len:.1f} words; FK grade {fk_grade:.1f}; "
            f"{complex_count} complex sentences ({complex_ratio:.0%})."
        )
        return {"scaled_score": round(scaled, 2), "sub_scores": sub_scores, "justification": justification}

    def _discourse(self, text, sentences):
        paragraphs = _split_paragraphs(text)
        n_para = len(paragraphs)
        marker_count = len(_MARKER_RE.findall(text))
        density = marker_count / max(1, len(sentences))

        para_coherence_scores = []
        for p in paragraphs:
            p_sents = _split_sentences(p)
            if len(p_sents) < 2:
                para_coherence_scores.append(0.5)
                continue
            words_sets = [set(_split_words(s)) for s in p_sents]
            overlaps = []
            for i in range(len(words_sets) - 1):
                a, b = words_sets[i], words_sets[i + 1]
                if not a or not b:
                    overlaps.append(0.0)
                    continue
                overlaps.append(len(a & b) / len(a | b))
            para_coherence_scores.append(sum(overlaps) / len(overlaps) if overlaps else 0.5)
        coherence = sum(para_coherence_scores) / len(para_coherence_scores) if para_coherence_scores else 0.5

        topic_continuity = coherence

        sub_scores = {
            "transition_marker_density": round(density, 4),
            "paragraph_coherence": round(coherence, 4),
            "topic_continuity": round(topic_continuity, 4),
            "num_paragraphs": n_para,
        }
        marker_part = min(1.0, density / 0.4) * 4.0
        coherence_part = min(1.0, coherence / 0.25) * 3.0
        structure_part = min(1.0, n_para / 4) * 2.0
        scaled = max(1.0, min(10.0, 1.0 + marker_part + coherence_part + structure_part))
        justification = (
            f"{n_para} paragraphs; {marker_count} discourse markers. "
            f"Organization: {coherence:.2f} paragraph-level coherence."
        )
        return {"scaled_score": round(scaled, 2), "sub_scores": sub_scores, "justification": justification}

    def score(self, essay: str) -> dict:
        sentences = _split_sentences(essay)
        words = _split_words(essay)

        return {
            "lexical": self._lexical(words),
            "sentence": self._sentence(sentences, words),
            "discourse": self._discourse(essay, sentences),
            "word_count": len(words),
            "sentence_count": len(sentences),
            "paragraph_count": len(_split_paragraphs(essay)),
        }


def _split_words(text: str):
    return re.findall(r"[A-Za-z']+", text)
