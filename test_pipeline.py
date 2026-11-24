"""22 offline tests for the AES-Nova pipeline. No network access or API keys are used."""
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.pop("GEMINI_API_KEY", None)

import numpy as np
import pytest

from pipeline.stage1_gec import GECAnnotator
from pipeline.stage1b_argument import ArgumentTagger, ROLES
from pipeline.stage2_rubric import PRESETS, TRAITS, RubricAgent
from pipeline.stage3_traits import TraitScorer
from pipeline.stage4_discourse_gnn import FEATURE_DIM, DiscourseGNN, RSTParser, node_features
from pipeline.stage5_pairwise import PairwiseRanker, load_anchors
from pipeline.stage5b_semantic import SemanticSimilarityScorer
from pipeline.stage6_transfer import CrossPromptTransfer
from pipeline.stage7_holistic import WEIGHTS, active_weights, effective_weights, rts_fuse
from pipeline.stage8_validator import ScoreValidator, welford

ESSAY = (
    "Technology has changed how students learn in school. I believe schools should use computers carefully. "
    "For example, students can research topics online in minutes. However, some students waste time on games. "
    "In conclusion, technology helps learning when teachers guide its use."
)


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


@pytest.fixture(scope="session")
def pipeline():
    from pipeline.orchestrator import AESNovaPipeline
    return AESNovaPipeline()


# ---- Stage 1 ----
def test_stage1_gec_basic():
    result = GECAnnotator().annotate("This are a essay. i dont think it have good grammar.")
    assert result["error_count"] >= 1
    assert result["word_count"] == 11
    assert 0.0 <= result["s_gec"] <= 1.0
    assert {"message", "offset", "length", "rule_id"} <= set(result["errors"][0])


def test_stage1_gec_formula():
    for text in ("This are a essay. i dont think it have good grammar.", ESSAY):
        r = GECAnnotator().annotate(text)
        expected = max(0.0, 1.0 - r["error_count"] / (0.05 * r["word_count"]))
        assert r["s_gec"] == pytest.approx(expected, abs=1e-4)


# ---- Stage 1b ----
def _role(sentences, idx):
    return ArgumentTagger().tag(sentences)["sentences"][idx]


def test_stage1b_claim_detection():
    t = _role(["Schools exist.", "I believe homework should be optional.", "Students sleep."], 1)
    assert t["role"] == "CLAIM" and t["cue_phrase"] == "i believe"


def test_stage1b_evidence_detection():
    t = _role(["Schools exist.", "For example, Finland assigns little homework.", "Students sleep."], 1)
    assert t["role"] == "EVIDENCE" and t["cue_phrase"] == "for example"


def test_stage1b_conclusion_detection():
    t = _role(["Schools exist.", "In conclusion, homework should be limited.", "Students sleep."], 1)
    assert t["role"] == "CONCLUSION" and t["cue_phrase"] == "in conclusion"


def test_stage1b_position_fallback():
    result = ArgumentTagger().tag(["Dogs are loyal pets.", "They bark at strangers.", "People love dogs."])
    roles = [s["role"] for s in result["sentences"]]
    assert roles == ["CLAIM", "BACKGROUND", "CONCLUSION"]
    assert result["sentences"][0]["cue_phrase"] == "position_prior"
    assert result["missing_roles"] == ["EVIDENCE", "REBUTTAL"]
    assert result["argumentation_score"] == pytest.approx(0.5)


# ---- Stage 2 ----
def test_stage2_rubric_offline():
    rubric = RubricAgent().get_rubric("Do you agree that schools should ban phones? Argue your position.")
    assert rubric["source"] == "static_preset"
    assert rubric["genre"] == "argumentative"
    assert rubric["weights"] == PRESETS["argumentative"]
    override = RubricAgent().get_rubric("Argue your position.", genre="narrative")
    assert override["genre"] == "narrative" and override["weights"] == PRESETS["narrative"]
    for name, weights in PRESETS.items():
        assert set(weights) == set(TRAITS), name
        assert sum(weights.values()) == pytest.approx(1.0), name


# ---- Stage 3 ----
def test_stage3_ttr_calculation():
    assert TraitScorer().lexical("the cat the dog")["ttr"] == pytest.approx(3 / 4)


def test_stage3_fk_grade():
    # 6 words, 1 sentence, 6 syllables: 0.39*6 + 11.8*1 - 15.59 = -1.45
    assert TraitScorer().sentence(["The cat sat on the mat."])["fk_grade"] == pytest.approx(-1.45, abs=0.01)


# ---- Stage 4 ----
def test_stage4_rst_parser_list_input():
    sentences = ["AI writes code.", "However, it makes mistakes.", "Therefore, humans review it.",
                 "For example, tests catch bugs.", "Finally, the code ships."]
    edges = RSTParser().parse(sentences, np.eye(5))
    assert len(edges) == len(sentences) - 1
    assert [e["relation"] for e in edges] == ["CONTRAST", "CAUSATION", "EVIDENCE", "SEQUENCE"]
    assert all(e["source"] + 1 == e["target"] for e in edges)
    with pytest.raises(TypeError):
        RSTParser().parse(" ".join(sentences))


def test_stage4_rst_cosine_fallback():
    s = ["Dogs run.", "Cats nap.", "Birds sing.", "Fish swim."]
    e = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [np.sqrt(0.75), 0.5]])
    edges = RSTParser().parse(s, e)
    assert [x["method"] for x in edges] == ["cosine"] * 3
    assert [x["relation"] for x in edges] == ["ELABORATION", "CONTRAST", "SEQUENCE"]  # sims 1.0, 0.0, 0.5


def test_stage4_graphsage_output_shape():
    sentences = ["AI writes code.", "However, it makes mistakes.", "Therefore, humans review it."]
    out = DiscourseGNN().analyze(sentences, np.random.default_rng(0).normal(size=(3, 384)).astype(np.float32),
                                 ["CLAIM", "REBUTTAL", "CONCLUSION"])
    for head in ("arg_clarity", "coherence", "org_structure"):
        assert 0.0 <= out[head] <= 10.0
    assert out["node_embeddings"].shape == (3, 128)
    assert out["essay_vector"].shape == (128,)


def test_stage4_node_features_391dim():
    sentences = ["One two.", "One two three four.", "One two three."]
    X = node_features(sentences, np.ones((3, 384), dtype=np.float32), ["CLAIM", "EVIDENCE", "CONCLUSION"])
    assert X.shape == (3, FEATURE_DIM) == (3, 391)
    assert X[:, 384:389].sum(axis=1).tolist() == [1.0, 1.0, 1.0]
    assert X[1, 384 + ROLES.index("EVIDENCE")] == 1.0
    assert X[:, 389].tolist() == pytest.approx([0.0, 1 / 3, 2 / 3])
    assert X[:, 390].tolist() == pytest.approx([2 / 3, 4 / 3, 1.0])


# ---- Stage 5 ----
def test_stage5_debiasing_tie_on_conflict():
    always_first = PairwiseRanker(judge=lambda first, second: "first")
    result = always_first.rank("Any essay at all.")
    assert [c["verdict"] for c in result["comparisons"]] == ["TIE"] * 5
    assert all(c["confidence"] == 0.5 for c in result["comparisons"])
    assert result["confidence"] == 0.0 and result["win_rate"] == 0.5


def test_stage5_win_rate_calculation():
    essay = "The essay under test."
    weak = {a["essay"] for a in load_anchors() if a["score"] < 6}

    def judge(first, second):  # essay beats anchors scored below 6, loses to the rest
        anchor = second if first == essay else first
        essay_wins = anchor in weak
        return "first" if (first == essay) == essay_wins else "second"

    result = PairwiseRanker(judge=judge).rank(essay)
    assert (result["wins"], result["losses"], result["ties"]) == (2, 3, 0)
    assert result["win_rate"] == pytest.approx(0.4)
    assert result["s_pairwise"] == pytest.approx(2.0 + 8.0 * 0.4)
    assert result["confidence"] == 1.0


# ---- Stage 5b ----
def test_stage5b_wmd_score_range():
    r = SemanticSimilarityScorer().score(ESSAY, prompt="Discuss technology in schools")
    assert 0.0 <= r["wmd_score"] <= 10.0
    assert r["anchor_closest"] in {a["id"] for a in load_anchors()}
    assert len(r["anchor_distances"]) == 5
    assert 0.0 <= r["adherence_pct"] <= 100.0
    assert sum(r["band_probs"].values()) == pytest.approx(100.0, abs=0.5)


# ---- Stage 6 ----
def test_stage6_transfer_confidence():
    t = CrossPromptTransfer()
    known = t.compute("Write a letter to the newspaper about the effects computers have on people.")
    assert known["closest_prompt_id"] == 1
    assert known["transfer_confidence"] > 0.7
    assert known["prompt_specific_weight_multiplier"] == 1.0
    assert t.compute("", prompt_id=3)["transfer_confidence"] == 1.0
    unrelated = t.compute("Explain the Krebs cycle in mitochondria.")
    assert unrelated["transfer_confidence"] < known["transfer_confidence"]


# ---- Stage 7 ----
def test_stage7_holistic_weights():
    assert WEIGHTS == {"s_disc": 0.30, "s_trait": 0.25, "s_pair": 0.20, "s_sem": 0.15, "s_xfer": 0.10}
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    reduced = effective_weights(0.5, base=WEIGHTS)
    assert sum(reduced.values()) == pytest.approx(1.0)
    assert reduced["s_pair"] < WEIGHTS["s_pair"] and reduced["s_disc"] > WEIGHTS["s_disc"]
    active, source = active_weights()
    assert source in {"paper", "fitted_dev_split"}
    assert set(active) == set(WEIGHTS) and sum(active.values()) == pytest.approx(1.0)
    assert all(w >= 0 for w in active.values())


def test_stage7_rts_fusion():
    candidates = {"trait_weighted": {"score": 7.1, "confidence": 0.75},
                  "pairwise": {"score": 9.5, "confidence": 0.80},
                  "holistic": {"score": 9.0, "confidence": 0.70}}
    expected = (7.1 * 0.75 + 9.5 * 0.80 + 9.0 * 0.70) / (0.75 + 0.80 + 0.70)
    assert rts_fuse(candidates) == pytest.approx(expected)
    assert round(rts_fuse(candidates), 2) == pytest.approx(8.54)  # the paper's 8.55 rounds from 8.544


# ---- Stage 8 ----
def test_stage8_bootstrap_ci():
    components = {"s_disc": 4.0, "s_trait": 6.5, "s_pair": 8.0, "s_sem": 7.0, "s_xfer": 5.5}
    final = sum(WEIGHTS[k] * v for k, v in components.items())
    r = ScoreValidator().validate(components, final, WEIGHTS)
    assert r["bootstrap_runs"] == 1000
    assert r["ci_lower"] < r["final_score"] < r["ci_upper"]
    sparse = {"s_disc": 0.8, "s_trait": 0.0, "s_pair": 0.1, "s_sem": 0.0, "s_xfer": 0.1}  # fitted weights can be 0
    final = sum(sparse[k] * v for k, v in components.items())
    r = ScoreValidator().validate(components, final, sparse)
    assert not np.isnan(r["ci_lower"]) and r["ci_lower"] <= r["final_score"] <= r["ci_upper"]


def test_stage8_welford_variance():
    values = [4.0, 6.5, 8.0, 7.0, 5.5, 2.0]
    mean, var = welford(values)
    assert mean == pytest.approx(np.mean(values))
    assert var == pytest.approx(np.var(values, ddof=1))
    flagged = ScoreValidator().validate(dict(enumerate([1.0, 9.0, 2.0, 9.5, 1.5, 8.0])), 5.0)
    assert flagged["consistency_flag"] and flagged["review_recommended"] and flagged["std_dev"] > 1.8


# ---- End to end ----
def test_full_pipeline_offline(pipeline):
    r = pipeline.score(ESSAY, prompt="Discuss technology in schools", human_score=6.0)
    assert 1.0 <= r["final_score"] <= 10.0
    assert r["grade"] in {"A", "B", "C", "D", "F"}
    assert r["ci_lower"] <= r["ci_upper"]
    assert set(r["trait_scores"]) == {"discourse_coherence", "lexical_resource", "sentence_quality"}
    assert set(r["gnn_traits"]) == {"arg_clarity", "coherence", "org_structure"}
    assert set(r["rts_candidates"]) == {"trait_weighted", "pairwise", "holistic"}
    assert r["argument_analysis"]["CLAIM"] >= 1 and r["argument_analysis"]["EVIDENCE"] >= 1
    assert r["pairwise"]["method"] == "feature"
    assert r["rubric"]["source"] == "static_preset"
    assert r["xai_feedback"]["source"] == "templates"
    assert set(r["xai_feedback"]["trait_feedback"]) == {"arg_clarity", "coherence", "org_structure", "lexical",
                                                         "sentence"}
    assert r["human_comparison"]["human"] == 6.0
