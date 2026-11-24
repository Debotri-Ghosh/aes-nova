"""Stage 5 continued: synthesizes trait-weighted, pairwise, and holistic
candidate scores into one confidence-weighted final score."""


class RankThenScore:
    def synthesize(self, candidates: dict) -> dict:
        """candidates: {name: {"score": float, "confidence": float}, ...}"""
        total_weight = sum(c["confidence"] for c in candidates.values())
        if total_weight > 0:
            fused = sum(c["score"] * c["confidence"] for c in candidates.values()) / total_weight
        else:
            fused = sum(c["score"] for c in candidates.values()) / max(1, len(candidates))

        scores = [c["score"] for c in candidates.values()]
        mean_score = sum(scores) / len(scores) if scores else 0.0
        variance = sum((s - mean_score) ** 2 for s in scores) / len(scores) if scores else 0.0

        parts = ", ".join(f"{name}={c['score']:.1f} (conf={c['confidence']:.2f})" for name, c in candidates.items())
        narrative = (
            f"Confidence-weighted synthesis of three candidates: {parts}. Final {fused:.2f}/10."
        )

        return {
            "candidates": candidates,
            "final_rts_score": round(fused, 2),
            "score_variance": round(variance, 4),
            "narrative": narrative,
        }
