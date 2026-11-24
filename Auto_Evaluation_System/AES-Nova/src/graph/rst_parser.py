"""Stage 4 (core): RST-style discourse relation parser.

Identifies rhetorical relations between adjacent/nearby sentences using
lexical cue-phrase matching, with a cosine-similarity-of-embeddings
fallback when no cue phrase matches.

CRITICAL: parse() accepts either a raw string OR a pre-split List[str].
When given a List[str], sentences are used directly and are NEVER
re-joined with " ".join() — doing so would destroy sentence boundary
information needed by downstream graph construction.
"""
import re
from typing import List, Tuple, Union

import numpy as np

RELATION_TYPES = ["ELABORATION", "CONTRAST", "CAUSATION", "EVIDENCE", "SEQUENCE", "CONCESSION"]

_RELATION_CUES = {
    "CONTRAST": re.compile(
        r"\b(however|but|on the other hand|in contrast|whereas|unlike|conversely|yet)\b", re.IGNORECASE),
    "CAUSATION": re.compile(
        r"\b(because|therefore|thus|hence|as a result|consequently|so that|due to|since)\b", re.IGNORECASE),
    "EVIDENCE": re.compile(
        r"\b(for example|for instance|according to|studies show|research (?:shows|indicates)|"
        r"data shows|evidence suggests|as shown by)\b", re.IGNORECASE),
    "SEQUENCE": re.compile(
        r"\b(first|second|third|next|then|finally|after that|subsequently|meanwhile)\b", re.IGNORECASE),
    "CONCESSION": re.compile(
        r"\b(although|even though|despite|while it is true|admittedly|granted)\b", re.IGNORECASE),
    "ELABORATION": re.compile(
        r"\b(moreover|furthermore|additionally|in addition|also|specifically|in particular)\b", re.IGNORECASE),
}


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class RSTParser:
    """Builds a lightweight RST-style discourse relation graph.

    parse() signature intentionally accepts Union[str, List[str]]:
      - List[str] input is used AS-IS (sentence boundaries preserved).
      - str input is split into sentences internally before analysis.
    """

    def __init__(self, embedder=None):
        self._embedder = embedder

    def _get_sentences(self, input_: Union[str, List[str]]) -> List[str]:
        if isinstance(input_, list):
            return input_
        return _split_sentences(input_)

    def _embed(self, sentences: List[str]) -> np.ndarray:
        if self._embedder is not None:
            try:
                return np.asarray(self._embedder.encode(sentences))
            except Exception:
                pass
        # Deterministic bag-of-words fallback embedding (no external deps).
        vocab = {}
        for s in sentences:
            for w in re.findall(r"[a-z']+", s.lower()):
                vocab.setdefault(w, len(vocab))
        dim = max(1, len(vocab))
        mat = np.zeros((len(sentences), dim))
        for i, s in enumerate(sentences):
            for w in re.findall(r"[a-z']+", s.lower()):
                mat[i, vocab[w]] += 1.0
        return mat

    def _lexical_relation(self, sent: str) -> Union[str, None]:
        for relation, pattern in _RELATION_CUES.items():
            if pattern.search(sent):
                return relation
        return None

    def parse(self, input_: Union[str, List[str]]) -> List[Tuple[int, int, str, float]]:
        sentences = self._get_sentences(input_)
        n = len(sentences)
        edges: List[Tuple[int, int, str, float]] = []
        if n < 2:
            return edges

        embeddings = self._embed(sentences)

        for i in range(n - 1):
            j = i + 1
            relation = self._lexical_relation(sentences[j])
            if relation is not None:
                edges.append((i, j, relation, 0.85))
                continue
            sim = _cosine(embeddings[i], embeddings[j])
            if sim >= 0.5:
                edges.append((i, j, "ELABORATION", round(float(sim), 4)))
            else:
                edges.append((i, j, "SEQUENCE", round(max(0.3, float(sim)), 4)))

        return edges


def parse(input_: Union[str, List[str]], embedder=None) -> List[Tuple[int, int, str, float]]:
    """Legacy functional wrapper for backward compatibility."""
    return RSTParser(embedder=embedder).parse(input_)
