import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class AESConfig:
    min_score: float = 1.0
    max_score: float = 10.0
    sentence_model: str = "all-MiniLM-L6-v2"
    gemini_model: str = "gemini-pro"
    api_port: int = int(os.environ.get("PORT", 5000))
    use_gec: bool = field(default_factory=lambda: _env_bool("USE_GEC", True))
    use_llm: bool = field(default_factory=lambda: _env_bool("USE_LLM", False) and bool(os.environ.get("GEMINI_API_KEY")))
    glove_path: str = os.environ.get("GLOVE_PATH", "glove.6B.100d.txt")
    gemini_api_key: str = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", ""))

    def clamp(self, score: float) -> float:
        return max(self.min_score, min(self.max_score, score))


CONFIG = AESConfig()
