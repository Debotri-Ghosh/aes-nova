"""AES-Nova v2 pipeline orchestrator.

Wires together all stages: GEC -> argument tagging -> rubric refinement ->
trait scoring -> [discourse graph + GNN] -> pairwise ranking -> semantic
similarity -> knowledge transfer -> holistic fusion -> validation ->
saliency mapping -> feedback generation.

The pipeline is LAZY initialized: heavy models (sentence embedder, GNN,
LanguageTool) are only loaded on the first call to score(), not at
import/construction time.
"""
import re
import time

import numpy as np

from src.feedback.gec_annotator import GECAnnotator
from src.feedback.argument_tagger import ArgumentTagger
from src.feedback.rubric_refiner import RubricRefiner
from src.feedback.saliency_mapper import SaliencyMapper
from src.feedback.feedback_generator import FeedbackGenerator

from src.graph.rst_parser import RSTParser
from src.graph.discourse_graph import DiscourseGraphBuilder
from src.graph.et_gnn import DiscourseGNN

from src.scoring.trait_scorer import TraitScorer
from src.scoring.pairwise_ranker import PairwiseRanker, ANCHOR_ESSAYS
from src.scoring.rank_then_score import RankThenScore
from src.scoring.semantic_similarity_scorer import SemanticSimilarityScorer
from src.scoring.knowledge_transfer import KnowledgeTransfer
from src.scoring.holistic_scorer import HolisticScorer
from src.scoring.score_validator import ScoreValidator

from src.utils.metrics import qwk, pearson_r, spearman_r, rmse, mae


def _split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


class AESNovaPipeline:
    VERSION = "2.0.0"

    def __init__(self):
        self._initialized = False

    def _lazy_init(self):
        if self._initialized:
            return

        self.gec = GECAnnotator()
        self.arg_tagger = ArgumentTagger()
        self.rubric_refiner = RubricRefiner()
        self.trait_scorer = TraitScorer()

        try:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            self.embedder = None

        self.rst_parser = RSTParser(embedder=self.embedder)
        self.graph_builder = DiscourseGraphBuilder()
        self.gnn = DiscourseGNN(input_dim=391)

        self.pairwise_ranker = PairwiseRanker()
        self.rank_then_score = RankThenScore()
        self.semantic_scorer = SemanticSimilarityScorer(embedder=self.embedder)
        self.knowledge_transfer = KnowledgeTransfer(embedder=self.embedder)
        self.holistic_scorer = HolisticScorer()
        self.score_validator = ScoreValidator()
        self.saliency_mapper = SaliencyMapper()
        self.feedback_generator = FeedbackGenerator()

        self._initialized = True

    def _embed_sentences(self, sentences):
        if self.embedder is not None:
            try:
                return np.asarray(self.embedder.encode(sentences))
            except Exception:
                pass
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

    def score(self, essay: str, prompt: str = "", rubric: str = "general",
              mode: str = "full", human_score: float = None) -> dict:
        self._lazy_init()
        start = time.time()

        # Stage 1: GEC
        gec_result = self.gec.annotate(essay)

        # Stage 1b: Argument tagging
        sentences = _split_sentences(essay)
        arg_result = self.arg_tagger.tag(sentences)

        # Stage 2: Rubric refinement
        rubric_result = self.rubric_refiner.refine(prompt, rubric)

        # Stage 3: Trait scoring
        traits = self.trait_scorer.score(essay)

        # Stage 4 (parallel path): discourse graph + GNN
        embeddings = self._embed_sentences(sentences) if sentences else np.zeros((0, 384))
        rst_edges = self.rst_parser.parse(sentences)  # pass List[str] directly
        arg_tags = [c["label"] for c in arg_result["components"]]
        graph_result = self.graph_builder.build(sentences, embeddings, rst_edges, arg_tags)
        gnn_result = self.gnn.run(graph_result.X, graph_result.A, graph_result.edges_dict)

        # Stage 5: Pairwise ranking + rank-then-score
        pairwise_result = self.pairwise_ranker.compare(essay, ANCHOR_ESSAYS)

        trait_avg = (traits["lexical"]["scaled_score"] + traits["sentence"]["scaled_score"] + traits["discourse"]["scaled_score"]) / 3
        gnn_avg = (gnn_result["arg_clarity"] + gnn_result["coherence"] + gnn_result["org_structure"]) / 3

        candidates = {
            "trait_weighted": {"score": round(trait_avg, 2), "confidence": 0.75},
            "pairwise": {"score": pairwise_result["pairwise_score"], "confidence": round(0.5 + 0.3 * pairwise_result["win_rate"], 2)},
            "holistic": {"score": round((trait_avg + gnn_avg) / 2, 2), "confidence": 0.70},
        }
        rts_result = self.rank_then_score.synthesize(candidates)

        # Stage 5b: Semantic similarity
        semantic_result = self.semantic_scorer.score(essay, prompt, ANCHOR_ESSAYS, human_score)

        # Stage 6: Knowledge transfer
        transfer_result = self.knowledge_transfer.compute(prompt)

        # Stage 7: Holistic fusion
        trait_components = {
            "lexical": traits["lexical"]["scaled_score"],
            "sentence": traits["sentence"]["scaled_score"],
            "discourse": traits["discourse"]["scaled_score"],
        }
        holistic_result = self.holistic_scorer.aggregate(
            s_gnn=gnn_avg,
            s_traits=trait_avg,
            s_pairwise=pairwise_result["pairwise_score"],
            s_semantic=semantic_result["wmd"]["wmd_score"],
            s_transfer=transfer_result["transfer_score"],
            trait_components=trait_components,
            gnn_components=gnn_result,
        )

        # Stage 8: Validation
        w = HolisticScorer.WEIGHTS
        component_scores = [gnn_avg, trait_avg, pairwise_result["pairwise_score"],
                            semantic_result["wmd"]["wmd_score"], transfer_result["transfer_score"]]
        component_weights = [w["gnn"], w["traits"], w["pairwise"], w["semantic"], w["transfer"]]
        expected_range = (human_score - 1.0, human_score + 1.0) if human_score is not None else None
        validation_result = self.score_validator.validate(
            component_scores, holistic_result["raw_score"], component_weights, expected_range)

        # Stage 9: Saliency + feedback
        saliency_result = self.saliency_mapper.map(graph_result.X, sentences, graph_result.A)
        feedback_result = self.feedback_generator.generate(
            {"lexical": traits["lexical"], "sentence": traits["sentence"], "discourse": traits["discourse"]},
            gec_result, arg_result,
        )

        elapsed = time.time() - start

        return {
            "final_score": validation_result["final_score"],
            "original_score": validation_result["original_score"],
            "confidence_interval": validation_result["confidence_interval"],
            "grade_letter": self.holistic_scorer.grade_letter(validation_result["final_score"]),
            "consistency_flag": validation_result["consistency_flag"],
            "bias_flag": validation_result["bias_flag"],
            "trait_vector": holistic_result["trait_vector"],
            "gnn_traits": {
                "arg_clarity": gnn_result["arg_clarity"],
                "coherence": gnn_result["coherence"],
                "org_structure": gnn_result["org_structure"],
            },
            "gec_errors": gec_result,
            "argument_structure": arg_result,
            "rubric": rubric_result,
            "trait_details": traits,
            "feedback_per_trait": feedback_result["feedback_per_trait"],
            "feedback_summary": feedback_result["feedback_summary"],
            "strengths": feedback_result["strengths"],
            "improvements": feedback_result["improvements"],
            "semantic_similarity": semantic_result,
            "knowledge_transfer": transfer_result,
            "saliency_map": saliency_result,
            "pairwise_comparisons": pairwise_result,
            "elapsed_seconds": round(elapsed, 4),
            "rts_synthesis": rts_result,
            "version": self.VERSION,
        }

    def batch_score(self, essays: list, prompt: str = "", rubric: str = "general",
                     human_scores: list = None) -> dict:
        self._lazy_init()
        results = []
        for i, essay in enumerate(essays):
            hs = human_scores[i] if human_scores and i < len(human_scores) else None
            results.append(self.score(essay, prompt=prompt, rubric=rubric, human_score=hs))

        machine_scores = [r["final_score"] for r in results]
        agreement = {}
        if human_scores and len(human_scores) == len(machine_scores):
            agreement = {
                "qwk": round(qwk(human_scores, machine_scores, 1, 10), 4),
                "pearson": round(pearson_r(human_scores, machine_scores), 4),
                "spearman": round(spearman_r(human_scores, machine_scores), 4),
                "rmse": round(rmse(human_scores, machine_scores), 4),
                "mae": round(mae(human_scores, machine_scores), 4),
                "mean_human": round(sum(human_scores) / len(human_scores), 2),
                "mean_machine": round(sum(machine_scores) / len(machine_scores), 2),
            }
            bias = agreement["mean_machine"] - agreement["mean_human"]
            agreement["bias_flag"] = "UNDERPREDICT" if bias < -0.3 else ("OVERPREDICT" if bias > 0.3 else "BALANCED")

            mismatches = sorted(
                [
                    {"index": i, "gap": round(abs(human_scores[i] - machine_scores[i]), 2),
                     "human": human_scores[i], "machine": machine_scores[i],
                     "snippet": essays[i][:60]}
                    for i in range(len(essays))
                ],
                key=lambda x: x["gap"], reverse=True,
            )[:5]
            agreement["top_mismatches"] = mismatches

        return {"results": results, "agreement": agreement}
