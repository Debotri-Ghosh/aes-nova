"""Shared text utilities and the singleton sentence embedder."""
import functools
import hashlib
import re
from pathlib import Path
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
EMBED_DIM = 384

# ASAP-AES anonymises named entities as @PERSON1, @CAPS2, ... — treat them as one ordinary word.
_ANON_RE = re.compile(r"@[A-Z]+[0-9]*")
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def clean_text(text: str) -> str:
    return _ANON_RE.sub("name", text or "")


def split_sentences(text: str) -> List[str]:
    text = clean_text(text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p and re.search(r"[A-Za-z]", p)]


def split_paragraphs(text: str) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", clean_text(text)) if p.strip()]
    return paras or [clean_text(text).strip()]


def words(text: str) -> List[str]:
    return _WORD_RE.findall(clean_text(text))


def syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    count, prev_vowel = 0, False
    for ch in w:
        is_vowel = ch in "aeiouy"
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if w.endswith("e") and not w.endswith("le") and count > 1:
        count -= 1
    return max(1, count)


@functools.lru_cache(maxsize=1)
def get_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    except Exception:
        return None


def _hashed_bow(texts: List[str]) -> np.ndarray:
    """Deterministic 384-d bag-of-words embedding used only when MiniLM cannot be loaded."""
    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in words(t.lower()):
            out[i, int(hashlib.md5(w.encode()).hexdigest()[:8], 16) % EMBED_DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


def embed(texts: List[str]) -> np.ndarray:
    texts = list(texts)
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    model = get_embedder()
    if model is None:
        return _hashed_bow(texts)
    return np.asarray(model.encode(texts, convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)


def embedder_name() -> str:
    return "all-MiniLM-L6-v2" if get_embedder() is not None else "hashed-bow-fallback"


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def phrase_regex(phrases) -> re.Pattern:
    alts = sorted((re.escape(p) for p in phrases), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(alts) + r")\b", re.IGNORECASE)
