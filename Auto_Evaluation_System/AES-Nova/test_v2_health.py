"""AES-Nova v2 health check suite — sections S1 through S6."""
import sys
import traceback

PASS = []
FAIL = []


def section(name):
    def decorator(fn):
        def wrapper():
            try:
                fn()
                PASS.append(name)
                print(f"[PASS] {name}")
            except Exception as e:
                FAIL.append((name, str(e)))
                print(f"[FAIL] {name}: {e}")
                traceback.print_exc()
        return wrapper
    return decorator


@section("S1: Import health (all 10 core modules)")
def s1():
    from src.feedback.gec_annotator import GECAnnotator
    from src.feedback.argument_tagger import ArgumentTagger
    from src.feedback.rubric_refiner import RubricRefiner
    from src.feedback.saliency_mapper import SaliencyMapper
    from src.feedback.feedback_generator import FeedbackGenerator
    from src.graph.rst_parser import RSTParser
    from src.graph.discourse_graph import DiscourseGraphBuilder
    from src.graph.et_gnn import DiscourseGNN
    from src.scoring.trait_scorer import TraitScorer
    from src.scoring.pairwise_ranker import PairwiseRanker
    assert all([GECAnnotator, ArgumentTagger, RubricRefiner, SaliencyMapper, FeedbackGenerator,
                RSTParser, DiscourseGraphBuilder, DiscourseGNN, TraitScorer, PairwiseRanker])


@section("S2a: RST Parser — List[str] input, edges >= N-1")
def s2a():
    from src.graph.rst_parser import RSTParser
    sentences = [
        "AI is transforming the IT sector.",
        "For example, machine learning automates code review.",
        "However, this raises concerns about job displacement.",
        "Therefore, workers must adapt their skills.",
        "In conclusion, AI's impact depends on workforce adaptation.",
    ]
    parser = RSTParser()
    edges = parser.parse(sentences)  # List[str] passed directly
    assert len(edges) >= len(sentences) - 1, f"expected >= {len(sentences)-1} edges, got {len(edges)}"
    for src, tgt, relation, conf in edges:
        assert isinstance(src, int) and isinstance(tgt, int)
        assert relation in ["ELABORATION", "CONTRAST", "CAUSATION", "EVIDENCE", "SEQUENCE", "CONCESSION"]


@section("S2b: DiscourseGraph — X shape (N,391), A shape (N,N)")
def s2b():
    import numpy as np
    from src.graph.rst_parser import RSTParser
    from src.graph.discourse_graph import DiscourseGraphBuilder
    from src.feedback.argument_tagger import ArgumentTagger

    sentences = [
        "AI is transforming the IT sector.",
        "For example, machine learning automates code review.",
        "However, this raises concerns about job displacement.",
    ]
    N = len(sentences)
    embeddings = np.random.rand(N, 384)
    edges = RSTParser().parse(sentences)
    arg_tags = [c["label"] for c in ArgumentTagger().tag(sentences)["components"]]

    result = DiscourseGraphBuilder().build(sentences, embeddings, edges, arg_tags)
    assert result.X.shape == (N, 391), f"X shape {result.X.shape} != ({N}, 391)"
    assert result.A.shape == (N, N), f"A shape {result.A.shape} != ({N}, {N})"
    assert result.feature_dim == 391


@section("S2c: DiscourseGNN — 128-dim output, trait scores in [0,10]")
def s2c():
    import numpy as np
    from src.graph.rst_parser import RSTParser
    from src.graph.discourse_graph import DiscourseGraphBuilder
    from src.graph.et_gnn import DiscourseGNN
    from src.feedback.argument_tagger import ArgumentTagger

    sentences = [
        "AI is transforming the IT sector.",
        "For example, machine learning automates code review.",
        "However, this raises concerns about job displacement.",
        "Therefore, workers must adapt their skills.",
    ]
    N = len(sentences)
    embeddings = np.random.rand(N, 384)
    edges = RSTParser().parse(sentences)
    arg_tags = [c["label"] for c in ArgumentTagger().tag(sentences)["components"]]
    graph = DiscourseGraphBuilder().build(sentences, embeddings, edges, arg_tags)

    gnn = DiscourseGNN(input_dim=graph.feature_dim)
    out = gnn.run(graph.X, graph.A, graph.edges_dict)
    assert len(out["essay_vector"]) == 128, f"essay_vector dim {len(out['essay_vector'])} != 128"
    for key in ("arg_clarity", "coherence", "org_structure"):
        assert 0 <= out[key] <= 10, f"{key}={out[key]} out of [0,10]"


@section("S3: PairwiseRanker heuristic mode")
def s3():
    from src.scoring.pairwise_ranker import PairwiseRanker, ANCHOR_ESSAYS
    ranker = PairwiseRanker()
    assert ranker._llm is None, "expected heuristic mode (no LLM configured)"
    result = ranker.compare("This is a short test essay about AI in the IT sector.", ANCHOR_ESSAYS)
    assert len(result["comparisons"]) == len(ANCHOR_ESSAYS)
    assert 0.0 <= result["win_rate"] <= 1.0
    for c in result["comparisons"]:
        assert c["winner"] in ("Essay", "Anchor", "TIE")
        assert c["method"] == "feature"


@section("S4: HolisticScorer 7-trait aggregation")
def s4():
    from src.scoring.holistic_scorer import HolisticScorer
    scorer = HolisticScorer()
    result = scorer.aggregate(
        s_gnn=6.0, s_traits=7.0, s_pairwise=8.0, s_semantic=6.5, s_transfer=7.5,
        trait_components={"lexical": 8.0, "sentence": 6.0, "discourse": 7.0},
        gnn_components={"arg_clarity": 5.0, "coherence": 6.0, "org_structure": 6.5},
    )
    assert set(result["trait_vector"].keys()) == {
        "lexical", "sentence", "discourse", "arg_clarity", "coherence", "org_structure", "justifying_persuasiveness"
    }
    assert 1.0 <= result["raw_score"] <= 10.0
    assert result["grade_letter"] in ("A+", "A", "B+", "B", "C+", "C", "D", "F")


@section("S5: Full pipeline integration (end-to-end)")
def s5():
    from pipeline import AESNovaPipeline
    pipeline = AESNovaPipeline()
    essay = (
        "Artificial Intelligence has emerged as one of the most transformative forces in the information "
        "technology sector. AI-driven automation has increased productivity across software development, "
        "testing, and deployment pipelines. For example, machine learning models now assist in code review "
        "and bug detection. However, this shift has also raised concerns about job displacement for entry-level "
        "developers. Despite these concerns, many argue that AI creates new categories of employment. "
        "Therefore, IT professionals who adapt by developing AI literacy are more likely to thrive. "
        "In conclusion, while AI's disruption of the IT sector is significant, its long-term impact depends "
        "on how effectively the workforce adapts to these changes."
    )
    result = pipeline.score(essay, prompt="Discuss the impact of AI on the IT sector")
    for key in ("final_score", "grade_letter", "trait_vector", "gnn_traits", "confidence_interval"):
        assert key in result, f"missing key {key} in pipeline result"
    assert 1.0 <= result["final_score"] <= 10.0


@section("S6: Regression tests — types, bounds, edge cases")
def s6():
    from pipeline import AESNovaPipeline
    pipeline = AESNovaPipeline()

    # Edge case: very short essay
    result = pipeline.score("Short essay.", prompt="")
    assert isinstance(result["final_score"], float)
    assert 1.0 <= result["final_score"] <= 10.0
    assert isinstance(result["confidence_interval"], tuple)
    assert result["consistency_flag"] in ("OK", "REVIEW_RECOMMENDED")

    # Edge case: single sentence
    result2 = pipeline.score("The quick brown fox jumps over the lazy dog.")
    assert isinstance(result2["grade_letter"], str)


def main():
    s1(); s2a(); s2b(); s2c(); s3(); s4(); s5(); s6()
    print("\n" + "=" * 50)
    print(f"SUMMARY: {len(PASS)} passed, {len(FAIL)} failed")
    for name, err in FAIL:
        print(f"  FAILED: {name} -> {err}")
    print("=" * 50)
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
