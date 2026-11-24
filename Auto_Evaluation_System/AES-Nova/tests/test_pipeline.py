"""Pytest unit tests for AESNovaPipeline and key stage modules."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from pipeline import AESNovaPipeline
from src.graph.rst_parser import RSTParser
from src.graph.discourse_graph import DiscourseGraphBuilder
from src.feedback.gec_annotator import GECAnnotator
from src.feedback.argument_tagger import ArgumentTagger
from src.scoring.trait_scorer import TraitScorer

SAMPLE_ESSAY = (
    "Artificial Intelligence has emerged as one of the most transformative forces in the information "
    "technology sector. For example, machine learning models now assist in code review. However, this "
    "shift has also raised concerns about job displacement. Therefore, IT professionals must adapt. "
    "In conclusion, AI's impact depends on how effectively the workforce adapts."
)


@pytest.fixture(scope="module")
def pipeline():
    return AESNovaPipeline()


def test_pipeline_score_keys(pipeline):
    result = pipeline.score(SAMPLE_ESSAY, prompt="Discuss the impact of AI on the IT sector")
    required_keys = {
        "final_score", "original_score", "confidence_interval", "grade_letter",
        "consistency_flag", "bias_flag", "trait_vector", "gnn_traits", "gec_errors",
        "feedback_per_trait", "feedback_summary", "strengths", "improvements",
        "semantic_similarity", "saliency_map", "pairwise_comparisons",
        "elapsed_seconds", "rts_synthesis",
    }
    assert required_keys.issubset(result.keys())


def test_pipeline_score_bounds(pipeline):
    result = pipeline.score(SAMPLE_ESSAY)
    assert 1.0 <= result["final_score"] <= 10.0


def test_batch_score(pipeline):
    essays = [SAMPLE_ESSAY, "Short essay about AI."]
    human_scores = [7.0, 3.0]
    result = pipeline.batch_score(essays, human_scores=human_scores)
    assert len(result["results"]) == 2
    assert "qwk" in result["agreement"]


def test_rst_parser_accepts_list():
    sentences = ["First sentence here.", "However, the second contrasts it.", "Finally, a conclusion."]
    edges = RSTParser().parse(sentences)
    assert len(edges) >= len(sentences) - 1


def test_discourse_graph_feature_dim():
    import numpy as np
    sentences = ["One.", "Two sentences now.", "Three sentences total."]
    embeddings = np.random.rand(3, 384)
    edges = RSTParser().parse(sentences)
    arg_tags = ["CLAIM", "EVIDENCE", "CONCLUSION"]
    result = DiscourseGraphBuilder().build(sentences, embeddings, edges, arg_tags)
    assert result.X.shape[1] == 391


def test_gec_annotator_runs():
    result = GECAnnotator().annotate("This is a test essay with a eror.")
    assert "gec_score" in result
    assert 0.0 <= result["gec_score"] <= 1.0


def test_argument_tagger_runs():
    result = ArgumentTagger().tag(SAMPLE_ESSAY)
    assert "argumentation_score" in result
    assert set(result["component_counts"].keys()) == {"CLAIM", "EVIDENCE", "REBUTTAL", "CONCLUSION", "BACKGROUND"}


def test_trait_scorer_runs():
    result = TraitScorer().score(SAMPLE_ESSAY)
    for level in ("lexical", "sentence", "discourse"):
        assert 1.0 <= result[level]["scaled_score"] <= 10.0
