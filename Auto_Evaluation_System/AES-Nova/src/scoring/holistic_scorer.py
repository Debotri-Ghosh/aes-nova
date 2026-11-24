"""Stage 7: Holistic weighted fusion of all component scores into a final
score, 7-key trait vector, and letter grade."""

GRADE_BANDS = [
    (9.0, 10.0, "A+"),
    (8.0, 8.99, "A"),
    (7.0, 7.99, "B+"),
    (6.0, 6.99, "B"),
    (5.0, 5.99, "C+"),
    (4.0, 4.99, "C"),
    (3.0, 3.99, "D"),
    (1.0, 2.99, "F"),
]


class HolisticScorer:
    WEIGHTS = {
        "gnn": 0.30,
        "traits": 0.25,
        "pairwise": 0.20,
        "semantic": 0.15,
        "transfer": 0.10,
    }

    def grade_letter(self, score: float) -> str:
        for lo, hi, letter in GRADE_BANDS:
            if lo <= score <= hi:
                return letter
        return "F" if score < 1.0 else "A+"

    def aggregate(self, s_gnn: float, s_traits: float, s_pairwise: float,
                  s_semantic: float, s_transfer: float, trait_components: dict,
                  gnn_components: dict) -> dict:
        s_raw = (
            self.WEIGHTS["gnn"] * s_gnn
            + self.WEIGHTS["traits"] * s_traits
            + self.WEIGHTS["pairwise"] * s_pairwise
            + self.WEIGHTS["semantic"] * s_semantic
            + self.WEIGHTS["transfer"] * s_transfer
        )
        s_raw = max(1.0, min(10.0, s_raw))

        justifying_persuasiveness = round(
            0.5 * gnn_components.get("arg_clarity", 5.0) + 0.5 * trait_components.get("discourse", 5.0), 2
        )

        trait_vector = {
            "lexical": trait_components.get("lexical", 5.0),
            "sentence": trait_components.get("sentence", 5.0),
            "discourse": trait_components.get("discourse", 5.0),
            "arg_clarity": gnn_components.get("arg_clarity", 5.0),
            "coherence": gnn_components.get("coherence", 5.0),
            "org_structure": gnn_components.get("org_structure", 5.0),
            "justifying_persuasiveness": justifying_persuasiveness,
        }

        return {
            "raw_score": round(s_raw, 2),
            "grade_letter": self.grade_letter(s_raw),
            "trait_vector": trait_vector,
            "weights": self.WEIGHTS,
        }
