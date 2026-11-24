"""AES-Nova / TAXIES v2.0.0 — 9-stage automated essay scoring pipeline."""
__version__ = "2.0.0"


def __getattr__(name):
    # Lazy so that importing a single stage does not load torch, MiniLM and LanguageTool.
    if name == "AESNovaPipeline":
        from pipeline.orchestrator import AESNovaPipeline
        return AESNovaPipeline
    raise AttributeError(name)
