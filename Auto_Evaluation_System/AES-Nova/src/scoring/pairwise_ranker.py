"""Stage 5: Pairwise comparison against anchor essays, with position-swap
debiasing in LLM mode and a feature-comparison heuristic fallback."""
import math
import re

from src.utils.config import CONFIG

ANCHOR_ESSAYS = {
    "anchor_1": {
        "score": 2.0,
        "text": (
            "AI is good. It help people. Technology is good for us I think. "
            "It make things fast. The end."
        ),
    },
    "anchor_2": {
        "score": 4.0,
        "text": (
            "Artificial Intelligence is changing a lot of things today. Many companies use AI to do work faster. "
            "Some people think AI will take jobs. Other people think AI will create new jobs. "
            "In my opinion AI is helpful but we need to be careful. AI is good for the IT sector because it helps "
            "automate tasks. There are some problems too, like data privacy. Overall AI has good and bad sides."
        ),
    },
    "anchor_3": {
        "score": 6.0,
        "text": (
            "The impact of Artificial Intelligence on the IT sector has been substantial in recent years. "
            "AI technologies such as machine learning and natural language processing have automated many routine "
            "tasks, allowing IT professionals to focus on more complex problems. For example, AI-powered code review "
            "tools can identify bugs faster than manual inspection. However, this automation has also raised concerns "
            "about job displacement among entry-level developers. Companies are investing heavily in AI research to "
            "stay competitive. In conclusion, AI presents both opportunities and challenges for the IT workforce, and "
            "adapting to these changes will be essential for long-term career growth."
        ),
    },
    "anchor_4": {
        "score": 8.0,
        "text": (
            "The rapid advancement of Artificial Intelligence has fundamentally reshaped the information technology "
            "sector, introducing both unprecedented opportunities and significant challenges. On one hand, AI-driven "
            "automation has dramatically increased productivity; for instance, machine learning models now handle "
            "routine debugging, testing, and even code generation tasks that once required extensive human effort. "
            "Furthermore, AI-powered analytics enable companies to make data-driven decisions with remarkable "
            "precision. On the other hand, this transformation has sparked legitimate concerns about workforce "
            "displacement, particularly for roles centered on repetitive technical tasks. Nevertheless, history "
            "suggests that technological revolutions tend to create new categories of employment even as they "
            "eliminate others. Therefore, IT professionals who proactively develop AI literacy and complementary "
            "skills, such as system architecture and ethical oversight, are likely to thrive. In conclusion, while AI's "
            "disruption of the IT sector is undeniable, its net effect will depend heavily on how effectively the "
            "workforce adapts to this new technological paradigm."
        ),
    },
    "anchor_5": {
        "score": 9.5,
        "text": (
            "Artificial Intelligence has emerged as perhaps the single most transformative force reshaping the "
            "information technology sector in the twenty-first century, fundamentally altering not only how software "
            "is built but also who builds it and why. Historically, IT labor was organized around discrete, "
            "repeatable tasks, debugging, quality assurance, and incremental feature development, that rewarded "
            "procedural expertise. Today, however, generative AI systems can autonomously draft code, identify "
            "security vulnerabilities, and even architect entire microservice ecosystems, compelling the industry to "
            "redefine the value of human contribution. Critics rightly caution that this shift threatens to displace "
            "entry-level engineers whose work was most easily automated; indeed, several industry surveys since 2023 "
            "report measurable contractions in junior developer hiring. Yet this concern, while valid, risks "
            "obscuring a more nuanced reality: AI has simultaneously created an urgent demand for specialists in "
            "model governance, prompt engineering, and human-AI collaborative design, roles that scarcely existed a "
            "decade ago. Moreover, the productivity gains unlocked by AI-assisted development, often cited at twenty "
            "to forty percent efficiency improvements, have allowed smaller teams to compete with the output of "
            "far larger organizations, democratizing innovation across the sector. Ultimately, the central challenge "
            "facing the IT industry is not whether AI will disrupt employment, it already has, but whether "
            "institutions, educational and corporate alike, can evolve quickly enough to channel that disruption "
            "toward sustainable, equitable growth rather than simple attrition."
        ),
    },
}


def _features(text: str) -> dict:
    words = re.findall(r"[A-Za-z']+", text)
    W = len(words)
    unique = set(w.lower() for w in words)
    ttr = len(unique) / W if W else 0.0
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    n_sent = len(sentences)

    def syll(w):
        w = w.lower()
        v = "aeiouy"
        c = sum(1 for i, ch in enumerate(w) if ch in v and (i == 0 or w[i - 1] not in v))
        return max(1, c)

    n_syll = sum(syll(w) for w in words)
    fk = 0.39 * (W / n_sent) + 11.8 * (n_syll / W) - 15.59 if W and n_sent else 0.0

    # Moving-average TTR: raw TTR is inflated for short texts.
    lowered = [w.lower() for w in words]
    window = 25
    if W > window:
        mattr = sum(len(set(lowered[i:i + window])) / window for i in range(W - window + 1)) / (W - window + 1)
    else:
        mattr = ttr * (W / window) if W else 0.0
    return {"word_count": W, "ttr": ttr, "mattr": mattr, "flesch_kincaid": fk}


# (feature, scale) — differences are divided by scale so each feature contributes comparably.
_PAIRWISE_FEATURES = (("log_words", 0.5), ("mattr", 0.04), ("fk_capped", 2.0))


class PairwiseRanker:
    def __init__(self):
        self._llm = None
        if CONFIG.use_llm:
            try:
                import google.generativeai as genai
                genai.configure(api_key=CONFIG.gemini_api_key)
                self._llm = genai.GenerativeModel(CONFIG.gemini_model)
            except Exception:
                self._llm = None

    def _heuristic_compare(self, essay_text: str, anchor_text: str, anchor_score: float):
        def derived(f):
            return {
                "log_words": math.log(max(1, f["word_count"])),
                "mattr": f["mattr"],
                "fk_capped": max(0.0, min(14.0, f["flesch_kincaid"])),
            }

        ef = derived(_features(essay_text))
        af = derived(_features(anchor_text))
        diff = sum((ef[k] - af[k]) / scale for k, scale in _PAIRWISE_FEATURES)

        if abs(diff) < 0.5:
            winner, confidence = "TIE", 0.5
        else:
            winner = "Essay" if diff > 0 else "Anchor"
            confidence = min(0.95, 0.55 + 0.1 * abs(diff))

        return winner, round(confidence, 2), "feature"

    def _llm_compare(self, essay_text: str, anchor_text: str, anchor_score: float):
        try:
            prompt_ab = (
                f"Compare these two essays. Essay A:\n{essay_text}\n\nEssay B (reference, scored {anchor_score}/10):\n"
                f"{anchor_text}\n\nWhich is better written, A or B? Reply with only 'A' or 'B'."
            )
            prompt_ba = (
                f"Compare these two essays. Essay A (reference, scored {anchor_score}/10):\n{anchor_text}\n\n"
                f"Essay B:\n{essay_text}\n\nWhich is better written, A or B? Reply with only 'A' or 'B'."
            )
            resp1 = self._llm.generate_content(prompt_ab).text.strip().upper()
            resp2 = self._llm.generate_content(prompt_ba).text.strip().upper()

            essay_wins_1 = resp1.startswith("A")
            essay_wins_2 = resp2.startswith("B")

            if essay_wins_1 == essay_wins_2:
                winner = "Essay" if essay_wins_1 else "Anchor"
                confidence = 0.9
            else:
                winner, confidence = "TIE", 0.5

            return winner, confidence, "llm_position_swap"
        except Exception:
            return self._heuristic_compare(essay_text, anchor_text, anchor_score)

    @staticmethod
    def _implied_score(comparisons) -> float:
        """Score that contradicts the fewest comparisons (confidence-weighted):
        a win implies essay > anchor, a loss implies essay < anchor, a tie ~= anchor."""
        bounds = sorted({1.0, 10.0} | {c["anchor_score"] for c in comparisons})
        candidates = [(lo + hi) / 2 for lo, hi in zip(bounds, bounds[1:])]
        candidates += [c["anchor_score"] for c in comparisons if c["winner"] == "TIE"]

        def cost(s):
            total = 0.0
            for c in comparisons:
                a, conf = c["anchor_score"], c["confidence"]
                if c["winner"] == "Essay" and s <= a:
                    total += conf
                elif c["winner"] == "Anchor" and s >= a:
                    total += conf
                elif c["winner"] == "TIE":
                    total += conf * min(1.0, abs(s - a) / 2)
            return total

        costs = [cost(s) for s in candidates]
        best = min(costs)
        winners = [s for s, c in zip(candidates, costs) if abs(c - best) < 1e-9]
        return round(max(1.0, min(10.0, sum(winners) / len(winners))), 2)

    def compare(self, essay_text: str, anchors: dict = None) -> dict:
        anchors = anchors or ANCHOR_ESSAYS
        comparisons = []
        wins = 0

        for anchor_id, anchor in anchors.items():
            if self._llm is not None:
                winner, confidence, method = self._llm_compare(essay_text, anchor["text"], anchor["score"])
            else:
                winner, confidence, method = self._heuristic_compare(essay_text, anchor["text"], anchor["score"])

            if winner == "Essay":
                wins += 1

            comparisons.append({
                "anchor_id": anchor_id,
                "anchor_score": anchor["score"],
                "winner": winner,
                "confidence": confidence,
                "method": method,
            })

        consistency_rate = round(wins / len(comparisons), 4) if comparisons else 0.0

        implied_score = self._implied_score(comparisons)

        return {
            "comparisons": comparisons,
            "consistency_rate": consistency_rate,
            "win_rate": consistency_rate,
            "pairwise_score": round(implied_score, 2),
        }
