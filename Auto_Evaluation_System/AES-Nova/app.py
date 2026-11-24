"""AES-Nova v2 Flask API."""
import os
import time

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

from pipeline import AESNovaPipeline
from src.utils.config import CONFIG
from src.feedback.rubric_refiner import RubricRefiner
from src.scoring.semantic_similarity_scorer import SemanticSimilarityScorer

app = Flask(__name__, static_folder="frontend", static_url_path="")
CORS(app)

_pipeline = AESNovaPipeline()
_rubric_refiner = RubricRefiner()
_server_start = time.time()


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "version": AESNovaPipeline.VERSION,
        "llm_status": "on" if CONFIG.use_llm else "off",
        "uptime": round(time.time() - _server_start, 2),
    })


@app.route("/api/rubric")
def get_rubric():
    rubric_type = request.args.get("type", "general")
    return jsonify(_rubric_refiner.refine(prompt="", rubric_type=rubric_type))


@app.route("/api/score", methods=["POST"])
def score_essay():
    data = request.get_json(force=True) or {}
    essay = data.get("essay", "")
    prompt = data.get("prompt", "")
    rubric = data.get("rubric", "general")
    human_score = data.get("human_score")

    if not essay or not essay.strip():
        return jsonify({"error": "essay text is required"}), 400

    result = _pipeline.score(essay, prompt=prompt, rubric=rubric, human_score=human_score)
    return jsonify(result)


@app.route("/api/batch_score", methods=["POST"])
def batch_score():
    data = request.get_json(force=True) or {}
    essays = data.get("essays", [])
    prompt = data.get("prompt", "")
    rubric = data.get("rubric", "general")
    human_scores = data.get("human_scores")

    if not essays:
        return jsonify({"error": "essays list is required"}), 400

    result = _pipeline.batch_score(essays, prompt=prompt, rubric=rubric, human_scores=human_scores)
    return jsonify(result)


@app.route("/api/compare_scores", methods=["POST"])
def compare_scores():
    data = request.get_json(force=True) or {}
    human_score = data.get("human_score")
    machine_score = data.get("machine_score")

    if human_score is None or machine_score is None:
        return jsonify({"error": "human_score and machine_score are required"}), 400

    scorer = SemanticSimilarityScorer()
    result = scorer.compare_human_machine(float(human_score), float(machine_score))
    return jsonify(result)


@app.route("/api/semantic_similarity", methods=["GET", "POST"])
def semantic_similarity():
    if request.method == "POST":
        data = request.get_json(force=True) or {}
    else:
        data = request.args

    essay = data.get("essay", "")
    prompt = data.get("prompt", "")

    if not essay:
        return jsonify({"error": "essay text is required"}), 400

    scorer = SemanticSimilarityScorer()
    result = scorer.score(essay, prompt=prompt)
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", CONFIG.api_port))
    app.run(host="0.0.0.0", port=port, debug=False)
