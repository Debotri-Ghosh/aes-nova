"""Runs the 9 stages in order: 1 -> 1b -> 2 -> 3 -> {4, 5, 5b in parallel} -> 6 -> 7 -> 8 -> 9."""
import time
from concurrent.futures import ThreadPoolExecutor

from pipeline.common import embed, embedder_name, get_embedder, split_sentences, words
from pipeline.stage1_gec import GECAnnotator
from pipeline.stage1b_argument import ArgumentTagger
from pipeline.stage2_rubric import RubricAgent
from pipeline.stage3_traits import TraitScorer
from pipeline.stage4_discourse_gnn import DiscourseGNN
from pipeline.stage5_pairwise import PairwiseRanker
from pipeline.stage5b_semantic import SemanticSimilarityScorer, glove_available
from pipeline.stage6_transfer import CrossPromptTransfer
from pipeline.stage7_holistic import HolisticScorer, active_weights, s_trait
from pipeline.stage8_validator import ScoreValidator
from pipeline.stage9_xai import XAIFeedbackGenerator


def agreement(human: float, machine: float) -> dict:
    gap = abs(human - machine)
    level = "HIGH" if gap <= 1.0 else ("MEDIUM" if gap <= 2.0 else "LOW")
    if gap < 0.25:
        direction = "AGREES"
    else:
        direction = "Machine UNDERESTIMATES" if machine < human else "Machine OVERESTIMATES"
    return {"human": round(human, 2), "machine": round(machine, 2), "gap": round(gap, 2),
            "agreement": level, "direction": direction}


class AESNovaPipeline:
    def __init__(self, warm_up: bool = True):
        get_embedder()  # load MiniLM once
        self.gec = GECAnnotator()
        self.tagger = ArgumentTagger()
        self.rubric = RubricAgent()
        self.traits = TraitScorer()
        self.gnn = DiscourseGNN()
        self.semantic = SemanticSimilarityScorer()
        self.transfer = CrossPromptTransfer()
        self.holistic = HolisticScorer()
        self.validator = ScoreValidator()
        self.xai = XAIFeedbackGenerator()
        self.pool = ThreadPoolExecutor(max_workers=4)
        if warm_up:
            self.gec.annotate("This is a warm up sentence.")
            glove_available()

    def status(self) -> dict:
        return {"embedder": embedder_name(), "gec": self.gec.method, "glove": glove_available(),
                "gnn_trained": self.gnn.trained}

    def score(self, essay: str, prompt: str = "", prompt_id: int = None, gemini_key: str = None,
              human_score: float = None, pairwise_method: str = "feature", genre: str = None) -> dict:
        t0 = time.perf_counter()
        timings = {}

        def timed(name, fn, *args, **kwargs):
            start = time.perf_counter()
            out = fn(*args, **kwargs)
            timings[name] = round(time.perf_counter() - start, 3)
            return out

        sentences = split_sentences(essay)
        gec_future = self.pool.submit(timed, "stage1_gec", self.gec.annotate, essay)
        arg = timed("stage1b_argument", self.tagger.tag, sentences)
        rubric = timed("stage2_rubric", self.rubric.get_rubric, prompt, prompt_id, gemini_key, genre)
        lexical = timed("stage3_lexical", self.traits.lexical, essay)
        sentence = timed("stage3_sentence", self.traits.sentence, sentences)
        embeddings = timed("embed_sentences", embed, sentences)

        ranker = PairwiseRanker(method=pairwise_method, gemini_key=gemini_key)
        gnn_f = self.pool.submit(timed, "stage4_gnn", self.gnn.analyze, sentences, embeddings, arg["roles"])
        pair_f = self.pool.submit(timed, "stage5_pairwise", ranker.rank, essay)
        sem_f = self.pool.submit(timed, "stage5b_semantic", self.semantic.score, essay, prompt)
        gnn, pairwise, semantic = gnn_f.result(), pair_f.result(), sem_f.result()
        gec = gec_future.result()

        transfer = timed("stage6_transfer", self.transfer.compute, prompt, prompt_id)
        discourse = self.traits.discourse(essay, sentences, gnn, embed)
        traits = {**lexical, **sentence, **discourse}

        s_disc = (gnn["arg_clarity"] + gnn["coherence"] + gnn["org_structure"]) / 3
        s_tr = s_trait(traits, rubric["level_weights"], gec["s_gec"])
        components = {"s_disc": s_disc, "s_trait": s_tr, "s_pair": pairwise["s_pairwise"],
                      "s_sem": semantic["wmd_score"]}
        base = active_weights()[0]
        s_core = sum(base[k] * v for k, v in components.items()) / sum(base[k] for k in components)
        components["s_xfer"] = self.transfer.s_xfer(transfer, s_core)
        holistic = self.holistic.aggregate(components, transfer["prompt_specific_weight_multiplier"])

        validation = self.validator.validate(
            {**components, "s_arg": arg["argumentation_score"] * 10}, holistic["final_score"], holistic["weights"])
        fusion = self.holistic.fuse(s_tr, pairwise, holistic["final_score"],
                                    validation["ci_upper"] - validation["ci_lower"])

        saliency = timed("stage9_saliency", self.gnn.saliency, sentences, embeddings, arg["roles"])
        xai = self.xai.generate(
            sentences,
            {"arg_clarity": gnn["arg_clarity"], "coherence": gnn["coherence"], "org_structure": gnn["org_structure"],
             "lexical": lexical["lexical_score"], "sentence": sentence["sentence_score"]},
            saliency, self.traits.per_sentence_lexical(sentences), [len(words(s)) for s in sentences],
            arg["missing_roles"], gemini_key)

        elapsed = time.perf_counter() - t0
        return {
            "final_score": holistic["final_score"],
            "grade": holistic["grade"],
            "ci_lower": validation["ci_lower"],
            "ci_upper": validation["ci_upper"],
            "trait_scores": {
                "discourse_coherence": discourse["discourse_score"],
                "lexical_resource": lexical["lexical_score"],
                "sentence_quality": sentence["sentence_score"],
            },
            "gnn_traits": {k: gnn[k] for k in ("arg_clarity", "coherence", "org_structure")},
            "argument_analysis": {
                **{r: arg[r] for r in ("BACKGROUND", "CLAIM", "CONCLUSION", "EVIDENCE", "REBUTTAL")},
                "missing_roles": arg["missing_roles"],
                "argumentation_score": round(arg["argumentation_score"] * 100, 1),
                "sentences": arg["sentences"],
            },
            "pairwise": pairwise,
            "rts_candidates": fusion["rts_candidates"],
            "s_fused": fusion["s_fused"],
            "semantic": semantic,
            "transfer": transfer,
            "rubric": rubric,
            "gec": {k: gec[k] for k in ("error_count", "word_count", "s_gec", "error_categories", "method")}
                   | {"errors": gec["errors"][:50]},
            "traits_detail": traits,
            "discourse_relations": gnn.get("relation_counts", {}),
            "component_scores": holistic["component_scores"],
            "holistic_weights": holistic["weights"],
            "weights_source": holistic["weights_source"],
            "validation": validation,
            "human_score": human_score,
            "human_comparison": agreement(human_score, holistic["final_score"]) if human_score is not None else None,
            "consistency_flag": validation["consistency_flag"],
            "processing_time_s": round(elapsed, 3),
            "stage_timings": timings,
            "xai_feedback": xai,
            "model_status": self.status(),
            "stats": {"words": len(words(essay)), "sentences": len(sentences),
                      "paragraphs": discourse["paragraph_count"]},
        }
