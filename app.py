"""AES-Nova / TAXIES v2.0.0 — Flask API and single-page frontend."""
import io
import os
import time

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

load_dotenv()

from pipeline import __version__
from pipeline.metrics import agreement_metrics
from pipeline.orchestrator import AESNovaPipeline, agreement
from pipeline.stage2_rubric import PRESETS, RubricAgent
from pipeline.stage5_pairwise import PairwiseRanker
from pipeline.stage6_transfer import PROMPT_RANGES, normalize_asap

MAX_ESSAY_CHARS = 20000
MAX_BATCH_ROWS = 500

app = Flask(__name__, static_folder="static", static_url_path="/static")
CORS(app)

print("Loading AES-Nova models (MiniLM, LanguageTool, GloVe, GraphSAGE)...", flush=True)
PIPELINE = AESNovaPipeline()
STARTED = time.time()
print(f"Ready: {PIPELINE.status()}", flush=True)


class BadRequest(ValueError):
    pass


@app.errorhandler(BadRequest)
def _bad_request(err):
    return jsonify({"error": str(err)}), 400


def _essay(value, field="essay") -> str:
    if not isinstance(value, str) or not value.strip():
        raise BadRequest(f"'{field}' is required")
    if len(value) > MAX_ESSAY_CHARS:
        raise BadRequest(f"'{field}' exceeds {MAX_ESSAY_CHARS} characters")
    return value


def _prompt_id(value):
    if value in (None, "", "none"):
        return None
    try:
        pid = int(value)
    except (TypeError, ValueError):
        raise BadRequest("'prompt_id' must be an integer 1-8")
    if pid not in PROMPT_RANGES:
        raise BadRequest("'prompt_id' must be an integer 1-8")
    return pid


def _genre(value):
    if value in (None, ""):
        return None
    if value not in PRESETS:
        raise BadRequest(f"'genre' must be one of: {', '.join(PRESETS)}")
    return value


def _score_value(value, field, lo=1.0, hi=10.0):
    if value in (None, ""):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise BadRequest(f"'{field}' must be a number")
    if not lo <= v <= hi:
        raise BadRequest(f"'{field}' must be between {lo} and {hi}")
    return v


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "version": __version__, "models": PIPELINE.status(),
                    "llm_server_key": bool(os.environ.get("GEMINI_API_KEY")),
                    "uptime_s": round(time.time() - STARTED, 1)})


@app.get("/api/rubric")
def rubric():
    return jsonify(RubricAgent().get_rubric(request.args.get("prompt", ""), _prompt_id(request.args.get("prompt_id"))))


@app.post("/api/score")
def score():
    body = request.get_json(silent=True) or {}
    result = PIPELINE.score(
        _essay(body.get("essay")),
        prompt=body.get("prompt") or "",
        prompt_id=_prompt_id(body.get("prompt_id")),
        gemini_key=body.get("gemini_key") or None,
        human_score=_score_value(body.get("human_score"), "human_score"),
        pairwise_method=body.get("pairwise_method") if body.get("pairwise_method") in ("feature", "llm", "hybrid")
        else "feature",
        genre=_genre(body.get("genre")),
    )
    return jsonify(result)


@app.post("/api/semantic_similarity")
def semantic_similarity():
    body = request.get_json(silent=True) or {}
    return jsonify(PIPELINE.semantic.score(_essay(body.get("essay")), body.get("prompt") or ""))


@app.post("/api/compare_scores")
def compare_scores():
    body = request.get_json(silent=True) or {}
    if "essay_a" in body or "essay_b" in body:
        a, b = _essay(body.get("essay_a"), "essay_a"), _essay(body.get("essay_b"), "essay_b")
        prompt = body.get("prompt") or ""
        ra, rb = PIPELINE.score(a, prompt=prompt), PIPELINE.score(b, prompt=prompt)
        head_to_head = PairwiseRanker().compare_pair(a, b)
        winner = {"WIN": "essay_a", "LOSS": "essay_b", "TIE": "tie"}[head_to_head["verdict"]]
        return jsonify({"essay_a": {k: ra[k] for k in ("final_score", "grade", "ci_lower", "ci_upper")},
                        "essay_b": {k: rb[k] for k in ("final_score", "grade", "ci_lower", "ci_upper")},
                        "score_difference": round(ra["final_score"] - rb["final_score"], 2),
                        "pairwise_winner": winner, "pairwise": head_to_head})
    human = _score_value(body.get("human_score"), "human_score")
    machine = _score_value(body.get("machine_score"), "machine_score")
    if human is None or machine is None:
        raise BadRequest("send either essay_a + essay_b, or human_score + machine_score")
    return jsonify(agreement(human, machine))


@app.post("/api/batch_score")
def batch_score():
    upload = request.files.get("file")
    if upload is None:
        raise BadRequest("upload a CSV file in the 'file' field")
    try:
        df = pd.read_csv(io.BytesIO(upload.read()))
    except Exception as exc:
        raise BadRequest(f"could not parse CSV: {exc}")
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"essay", "human_score"} <= set(df.columns):
        raise BadRequest("CSV must have columns: essay, human_score")
    df = df.dropna(subset=["essay", "human_score"])
    if df.empty:
        raise BadRequest("CSV has no rows with both essay and human_score")
    if len(df) > MAX_BATCH_ROWS:
        raise BadRequest(f"at most {MAX_BATCH_ROWS} essays per batch")

    prompt = request.form.get("prompt", "")
    prompt_id = _prompt_id(request.form.get("prompt_id"))
    human = pd.to_numeric(df["human_score"], errors="coerce")
    if human.isna().any():
        raise BadRequest("human_score must be numeric in every row")
    if prompt_id is not None:
        human = human.map(lambda raw: normalize_asap(raw, prompt_id))  # raw ASAP scores -> 1-10

    t0 = time.perf_counter()
    essays = df["essay"].astype(str).tolist()
    machine = [PIPELINE.score(e, prompt=prompt, prompt_id=prompt_id)["final_score"] for e in essays]
    metrics = agreement_metrics(human.tolist(), machine, essays)
    metrics["pairs"] = [{"human": round(h, 2), "machine": m} for h, m in zip(human.tolist(), machine)]
    metrics["processing_time_s"] = round(time.perf_counter() - t0, 2)
    return jsonify(metrics)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
