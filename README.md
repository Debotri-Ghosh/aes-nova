# AES-Nova (TAXIES v2.0.0)

**Trait-Aware eXplainable Integrated Essay Scoring.** A 9-stage automated essay scoring system with a web interface. Given an essay, it returns a 1–10 score with a letter grade, a 95% confidence interval, trait-level scores and feedback that points at specific sentences.

The design follows the research paper *"TAXIES: Trait-Aware eXplainable Integrated Essay Scoring"* (Debotri Ghosh, VIT Chennai). Where this implementation departs from the paper, [Deviations from the paper](#deviations-from-the-paper) explains why.

- **Stack:** Python 3.9+ (tested on 3.14), Flask 3, PyTorch (CPU only), sentence-transformers, LanguageTool, POT, and a single-file vanilla HTML/JS + Chart.js frontend.
- **Data:** ASAP-AES (12,976 essays across 8 prompts).
- **Runs fully offline.** Gemini is optional and only refines the rubric, the pairwise judge and the feedback wording.

---

## Contents

1. [Quick start](#quick-start)
2. [How it works](#how-it-works)
3. [The nine stages](#the-nine-stages)
4. [How the final score is built](#how-the-final-score-is-built)
5. [Training the discourse GNN](#training-the-discourse-gnn)
6. [Results](#results)
7. [Web interface](#web-interface)
8. [REST API](#rest-api)
9. [Tests](#tests)
10. [Project layout](#project-layout)
11. [Deviations from the paper](#deviations-from-the-paper)
12. [Known limitations](#known-limitations)
13. [Troubleshooting](#troubleshooting)

---

## Quick start

```bash
cd aes_project_run
source venv_new/bin/activate          # or create a fresh venv
pip install -r requirements.txt

python setup_dataset.py               # puts ASAP-AES in data/asap-aes/ and warms model caches
python train.py                       # optional: retrains the GNN (~5 min on CPU); weights already exist
python scripts/fit_weights.py         # optional: refits the holistic weights on the dev split
pytest test_pipeline.py -v            # 22 offline tests

python app.py                         # serves http://localhost:5000
```

> **macOS:** AirPlay Receiver usually occupies port 5000. Either turn it off (System Settings → General → AirDrop & Handoff) or run `PORT=5050 python app.py` and open http://localhost:5050.

On first run the system downloads these models and caches them locally; after that it needs no internet:

| Model | Size | Used by |
|---|---|---|
| all-MiniLM-L6-v2 (sentence embeddings) | ~90 MB | Stages 4, 5b, 6 |
| LanguageTool 6.x (needs Java 17+) | ~260 MB | Stage 1 |
| GloVe wiki-gigaword-100 | ~128 MB | Stage 5b |

---

## How it works

```mermaid
flowchart LR
    E[Essay + optional prompt] --> S1[1 · Grammar errors<br/>LanguageTool]
    E --> S1b[1b · Argument roles<br/>cue phrases]
    E --> S2[2 · Rubric weights<br/>genre preset / Gemini]
    E --> S3[3 · Lexical & sentence traits]
    S1b --> S4
    subgraph parallel [run in parallel]
      S4[4 · RST graph +<br/>GraphSAGE GNN]
      S5[5 · Debiased pairwise<br/>vs 5 anchors]
      S5b[5b · WMD + STS<br/>similarity]
    end
    E --> S5 & S5b
    S4 & S5 & S5b & S3 & S1 & S2 --> S6[6 · Cross-prompt transfer]
    S6 --> S7[7 · Holistic fusion<br/>+ RTS synthesis]
    S7 --> S8[8 · Welford check +<br/>bootstrap CI]
    S8 --> S9[9 · XAI feedback<br/>GNN saliency]
    S9 --> R[Score · grade · CI · traits · feedback]
```

`pipeline/orchestrator.py` runs the stages in this order. Stage 1 (grammar) runs on a background thread from the start, and Stages 4, 5 and 5b run concurrently. A 450-word essay takes about **0.4 s** end to end on a laptop CPU, against the paper's 3.6 s target. Grammar checking (~0.16 s) and WMD (~0.3 s) dominate the time.

Every model loads once when the server starts, not per request.

---

## The nine stages

### Stage 1: Grammar error annotation (`stage1_gec.py`)
LanguageTool finds errors, filtering out whitespace-only rules that misfire on ASAP's anonymisation tokens. If LanguageTool can't start (no Java, for example), six regex heuristics take over.

  **S_GEC = max(0, 1 − e / (0.05 · W))**, where *e* is the error count and *W* the word count. The score hits 0 at 5 errors per 100 words.

### Stage 1b: Argument role tagging (`stage1b_argument.py`)
Each sentence gets one of five roles: **CLAIM, EVIDENCE, REBUTTAL, CONCLUSION, BACKGROUND**. Cue phrases are checked in priority order, e.g. "I believe" → CLAIM, "for example" → EVIDENCE, "however" → REBUTTAL, "in conclusion" → CONCLUSION.

If no cue matches, a position prior applies: the first sentence becomes CLAIM, the last CONCLUSION, and the rest BACKGROUND.

  **argumentation_score = (4 − missing roles) / 4**, counted over the four non-background roles.

### Stage 2: Prompt-adaptive rubric (`stage2_rubric.py`)
The rubric weights 12 traits: argument clarity, evidence quality, logical flow, counterargument, lexical diversity, vocabulary level, word choice, sentence fluency, sentence variety, coherence, organization, and grammar mechanics.

- **Genre selection:** with an ASAP prompt ID, the genre comes from that prompt. Otherwise cue words in the prompt pick one of five presets (argumentative, narrative, source-based, reflective, default), or you choose one in the UI.
- **Gemini:** with a key, Gemini re-weights the chosen preset for the specific prompt.
- **Levels:** the 12 weights are collapsed into four level weights (lexical, sentence, discourse, grammar), which feed S_trait in Stage 7.

### Stage 3: Three-level trait scorer (`stage3_traits.py`)
Pure algebra, no neural networks.

| Level | Features |
|---|---|
| Lexical | type-token ratio; root TTR (length-corrected); share of words outside the 5,000 most common; mean word length |
| Sentence | Flesch–Kincaid grade = 0.39·(words/sentences) + 11.8·(syllables/words) − 15.59; sentence-length coefficient of variation; share of sentences with a subordinating conjunction |
| Discourse | transition phrases per sentence; paragraph drift (mean 1 − cosine between consecutive paragraph embeddings); the three GNN scores from Stage 4 |

Each feature is scaled to 0–1 between its 5th and 95th percentile on the ASAP training split (`models/trait_norms.json`), averaged, then multiplied by 10.

### Stage 4: Discourse graph + GraphSAGE (`stage4_discourse_gnn.py`) ★
This is the core of the system.

**RST parser.** It labels the relation between each pair of adjacent sentences as one of ELABORATION, CONTRAST, CAUSATION, EVIDENCE, SEQUENCE or CONCESSION. The relation comes from a cue phrase in the first few words of the second sentence. With no cue, it falls back to sentence-embedding cosine:

- sim ≥ 0.65 → ELABORATION
- sim ≤ 0.30 → CONTRAST
- otherwise → SEQUENCE

The parser only accepts `List[str]`. A joined string raises an error, which fixes the original bug where sentences were joined with `" ".join()` and their boundaries were lost.

**Node features (391 dimensions per sentence):**

  x_i = [ MiniLM embedding (384) ‖ one-hot argument role (5) ‖ position i/N (1) ‖ length / mean length (1) ]

**Network.** A 2-layer GraphSAGE with mean aggregation over a row-normalised, undirected adjacency matrix:

  h_i^(k) = ReLU( W · [ h_i^(k−1) ‖ MEAN{ h_j^(k−1) : j ∈ N(i) } ] ), with dimensions 391 → 256 → 128

Mean pooling gives a 128-dim essay vector. Three heads (128 → 1, sigmoid × 10) output **arg_clarity**, **coherence** and **org_structure**. Weights come from `models/graphsage_weights.pt`; see [Training](#training-the-discourse-gnn).

### Stage 5: Position-debiased pairwise ranking (`stage5_pairwise.py`)
The essay is compared with each of the 5 anchor essays in `anchors/anchor_essays.json` (scores 2.0, 4.0, 6.0, 7.5, 9.5), and every comparison runs in **both orders**:

| Order (essay, anchor) | Order (anchor, essay) | Verdict | Confidence |
|---|---|---|---|
| essay wins | essay wins | WIN | 1.0 |
| anchor wins | anchor wins | LOSS | 1.0 |
| disagree | | TIE | 0.5 |

  **win_rate = wins / (wins + losses)** (ties excluded), **S_pair = 2 + 8 · win_rate**, and confidence = share of decisive comparisons.

The default offline `feature` judge compares length-fair quality features: log word count, moving-average TTR, and capped FK grade. On a near-tie it falls back to whichever text came first, like a position-biased LLM, so the two orders disagree and the result is a TIE. The `llm` and `hybrid` modes use Gemini as the judge.

### Stage 5b: Semantic similarity (`stage5b_semantic.py`)
- **WMD:** Word Mover's Distance from the essay to each anchor, computed as exact optimal transport (POT) over GloVe-100 vectors. **wmd_score = 10 / (1 + min distance)**, and the closest anchor is starred in the UI.
- **STS prompt adherence:** MiniLM cosine between essay and prompt, shown as a percentage, mapped to a band (1-3, 3-5, 5-6, 6-8, 8-10) with a soft probability across all five bands.

### Stage 6: Cross-prompt transfer (`stage6_transfer.py`)
The prompt is embedded and compared with the eight ASAP prompts; **transfer_confidence** is the highest similarity, or 1.0 when you give an ASAP prompt ID.

- **Low confidence:** below 0.3, the prompt-specific components (S_pair, S_sem) are down-weighted in proportion.
- **S_xfer** pulls the essay's core score toward the closest ASAP prompt's average human score, more strongly the less familiar the prompt is.

It also holds the ASAP score ranges used to normalise raw scores to 1–10: normalised = 1 + 9 · (raw − min) / (max − min).

### Stage 7: Holistic fusion (`stage7_holistic.py`)
See [How the final score is built](#how-the-final-score-is-built).

### Stage 8: Validation (`stage8_validator.py`)
- **Welford's online algorithm** computes the variance of the component scores in one pass. If σ > 1.8, the essay is flagged **Review Recommended**, meaning its components disagree.
- **Bootstrap CI (B = 1000):** resample the weighted components with replacement, take the 2.5th and 97.5th percentiles of the resampled weighted means, and report those as the 95% CI.

### Stage 9: Explainable feedback (`stage9_xai.py`)
- **Saliency:** gradient × input on the GNN's node features ranks how much each sentence drove each discourse score, and the top 3 sentences per trait are shown.
- **Other traits:** lexical and sentence key sentences come from per-sentence features.
- **Feedback text:** a template library gives low, mid and high advice per trait. With a Gemini key, Gemini rewrites the overall summary instead.

---

## How the final score is built

**Holistic score (paper Equation 6):**

  S = 0.30·S_disc + 0.25·S_trait + 0.20·S_pair + 0.15·S_sem + 0.10·S_xfer

| Component | Meaning |
|---|---|
| S_disc | mean of the three GNN heads (Stage 4) |
| S_trait | rubric-level-weighted lexical, sentence, discourse and grammar scores (Stages 2, 3, 1) |
| S_pair | pairwise score (Stage 5) |
| S_sem | WMD score (Stage 5b) |
| S_xfer | transfer-adjusted core score (Stage 6) |

**The deployed weights differ.** The paper says its weights were chosen by minimising RMSE on a 10% dev split and rounding to 0.05. Running that same procedure on this implementation (`scripts/fit_weights.py`, 1,297 dev essays) gives different weights, and the system uses them because they are much more accurate:

| | S_disc | S_trait | S_pair | S_sem | S_xfer | Dev QWK | Dev RMSE |
|---|---|---|---|---|---|---|---|
| Paper | 0.30 | 0.25 | 0.20 | 0.15 | 0.10 | 0.502 | 1.71 |
| **Fitted (active)** | **0.80** | 0.00 | **0.10** | 0.00 | 0.10 | **0.727** | **1.34** |

The fitted weights live in `models/holistic_weights.json`; delete that file to revert to the paper's weights. The UI and API report which set was used (`weights_source`). S_trait and S_sem still appear as feedback, but with these weights they don't move the final score.

**RTS synthesis (paper Equation 5).** Three candidate scores are fused by confidence:

  S_fused = Σ c_k · s_k / Σ c_k, over trait_weighted (c = 0.75), pairwise (c = Stage 5 confidence) and holistic (c = 1 / (1 + CI width)).

S_fused is shown alongside the score for explanation. **The reported final score is the holistic score S**, clipped to 1–10.

**Grades:** 9–10 → A, 7–9 → B, 5–7 → C, 3–5 → D, below 3 → F.

---

## Training the discourse GNN

```bash
python train.py              # add --allow-synthetic only if you deliberately want the placeholder data
```

1. **Data.** Loads ASAP-AES and normalises each prompt's `domain1_score` to 1–10. The script refuses to run on fewer than 10,000 essays unless `--allow-synthetic` is passed, which guards against the synthetic placeholder file.
2. **Split.** 80/10/10 train/dev/test, stratified by prompt with seed 42, saved to `models/split.json` so every script uses the same split.
3. **Graphs.** Embeds all ~160k sentences once (about 2.5 min) and caches the 391-dim graphs in `models/cache/`.
4. **Loss.** Four terms:
   - MSE of the mean head against the holistic score
   - (1 − soft QWK) on the mean head
   - 0.1 × MSE of each head against the holistic score
   - MSE of each head against **real ASAP rater trait scores** where they exist (prompts 7–8): Ideas → arg_clarity, Organization → org_structure, Sentence Fluency → coherence (a proxy; ASAP has no coherence trait)
5. **Optimiser.** Adam, lr 1e-3, batch 64, up to 30 epochs, early stopping after 5 epochs without dev-QWK improvement.
6. **Outputs.** `models/graphsage_weights.pt`, `trait_norms.json` (Stage 3 percentiles) and `asap_prompt_stats.json` (Stage 6 prompt means).

The previous version, whose three heads all learned the holistic score only, is kept as `models/graphsage_weights.holistic_only.pt`.

---

## Results

All results are on held-out ASAP-AES test essays that took no part in training or weight fitting.

| System | Test essays | QWK | Pearson | RMSE | MAE | Bias |
|---|---|---|---|---|---|---|
| GNN alone | 1,297 (full test split) | 0.761 | 0.779 | 1.34 | n/a | n/a |
| GNN alone | 200 (25 per prompt) | 0.757 | 0.788 | 1.31 | 1.01 | balanced |
| **Full pipeline, fitted weights** | 200 (25 per prompt) | **0.741** | **0.797** | **1.31** | **1.00** | balanced (5.87 vs 6.19) |

**Per-prompt QWK** for the full pipeline: P1 0.21 · P2 0.63 · P3 0.80 · P4 0.76 · P5 0.62 · P6 0.73 · P7 0.78 · P8 0.25. Prompts 1 and 8 are weakest: P1 has a narrow score spread after normalisation, and P8 has the fewest essays (723).

**GNN trait heads** against ASAP rater traits on the test split, versus the plain mean of all heads:

| Head | ASAP trait | n | Head r | Mean-of-heads r |
|---|---|---|---|---|
| arg_clarity | Ideas / Ideas & Content | 229 | 0.72 | 0.64 |
| org_structure | Organization | 229 | 0.67 | 0.61 |
| coherence | Sentence Fluency (proxy) | 72 | 0.55 | 0.41 |

To reproduce:

```bash
python scripts/evaluate.py --limit 200              # full pipeline → results/eval_full_200.json
python scripts/evaluate.py --limit 200 --gnn-only   # GNN alone    → results/eval_gnn_200.json
```

---

## Web interface

`static/index.html` is a single file (vanilla HTML/CSS/JS + Chart.js 4.4) served at `/`.

| Tab | What it shows |
|---|---|
| **📝 Score Essay** | essay box with **Sample** and **Clear**; prompt, rubric (auto-detect or a preset), ASAP prompt ID, human score and optional Gemini key. Results include a donut score gauge with grade and CI, trait bars, GNN trait bars, and collapsible sections for grammar, argument structure, pairwise verdicts, candidate synthesis and justifications. |
| **🔍 Similarity Analysis** | WMD gauge with per-anchor distance table (closest starred), STS band heatmap, prompt adherence bar, and a Human vs Machine comparison (filled automatically when you enter a human score) |
| **📊 Batch & Comparison** | CSV upload (`essay`, `human_score` columns). Shows QWK, Pearson, Spearman, RMSE, MAE; a bias panel; a calibration curve; a score histogram; and the top 5 mismatches. Pick an ASAP prompt ID if the CSV holds raw ASAP scores. |

The header shows system status (grammar checker, GloVe, whether the GNN is trained), an LLM badge that turns on only when a Gemini key is present, and a **🌙 Dark / ☀️ Light** theme toggle that the browser remembers.

Older page versions are kept for reference: `index.light.html` (earlier light design) and `index.before-theme.html` (dark-only).

---

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | status, version, model availability, `llm_server_key`, uptime |
| GET | `/api/rubric?prompt=…&prompt_id=…` | rubric weights the system would use |
| POST | `/api/score` | full 9-stage pipeline on one essay |
| POST | `/api/semantic_similarity` | Stage 5b only |
| POST | `/api/compare_scores` | either two essays (`essay_a`, `essay_b`) or a `human_score` vs `machine_score` agreement check |
| POST | `/api/batch_score` | multipart CSV upload → agreement metrics (max 500 rows) |

**`POST /api/score`** example:

```json
{
  "essay": "…",                // required, ≤ 20,000 characters
  "prompt": "…",               // optional; drives rubric genre, adherence and transfer
  "prompt_id": 1,              // optional, 1–8 (ASAP)
  "genre": "argumentative",    // optional rubric override: argumentative | narrative | source_based | reflective | default
  "human_score": 7.5,          // optional, 1–10; adds human_comparison
  "gemini_key": "…",           // optional
  "pairwise_method": "feature" // feature | llm | hybrid
}
```

Main response fields:

- **Score:** `final_score`, `grade`, `ci_lower`, `ci_upper`, `consistency_flag`
- **Traits:** `trait_scores` (discourse_coherence, lexical_resource, sentence_quality), `gnn_traits`
- **Stage outputs:** `argument_analysis`, `pairwise`, `semantic`, `transfer`, `rubric`, `gec`
- **Fusion:** `rts_candidates`, `s_fused`, `component_scores`, `holistic_weights`, `weights_source`
- **Feedback:** `xai_feedback`, `human_comparison`
- **Diagnostics:** `stats`, `processing_time_s`, `stage_timings`

Invalid input returns HTTP 400 with `{"error": "…"}`.

`curl` example:

```bash
curl -X POST localhost:5000/api/score -H 'Content-Type: application/json' \
     -d '{"essay":"Computers help people learn. For example, students research online. In conclusion, they are useful.","prompt_id":1}'
```

---

## Tests

```bash
pytest test_pipeline.py -v
```

There are 22 tests, all run offline with no API keys. They cover:

- **Grammar:** the S_GEC formula
- **Argument roles:** cue phrases and the position prior
- **Rubric:** offline presets that sum to 1
- **Traits:** TTR and FK grade
- **Discourse GNN:** the RST parser's `List[str]` contract and cosine fallback, the 391-dim features, the GNN's output shapes and 0–10 range
- **Pairwise:** TIE on order conflict, win-rate arithmetic
- **Similarity and transfer:** WMD range, transfer confidence
- **Fusion and validation:** holistic weights summing to 1, the RTS formula, the bootstrap CI (including zero-weight components), the Welford variance
- **End to end:** one full pipeline run

---

## Project layout

```
aes_project_run/
├── app.py                    Flask API + serves the frontend
├── setup_dataset.py          finds/installs ASAP-AES (local copy → Kaggle → URL → synthetic) and warms caches
├── train.py                  trains the GraphSAGE model
├── test_pipeline.py          22 offline tests
├── requirements.txt
├── pipeline/
│   ├── orchestrator.py       runs the stages, assembles the response
│   ├── common.py             sentence/paragraph splitting, MiniLM embedding, shared helpers
│   ├── metrics.py            QWK, Pearson, Spearman, RMSE, MAE, bias, top mismatches
│   └── stage1_gec.py … stage9_xai.py
├── anchors/anchor_essays.json   5 reference essays (2.0 – 9.5)
├── models/
│   ├── graphsage_weights.pt          trained GNN (active)
│   ├── graphsage_weights.holistic_only.pt   previous GNN
│   ├── holistic_weights.json         fitted Stage 7 weights (delete to use the paper's)
│   ├── trait_norms.json, asap_prompt_stats.json, common_words_5000.txt, split.json
│   ├── glove/                        GloVe-100 cache
│   └── cache/                        embedded graphs, dev-split components
├── data/asap-aes/training_set_rel3.tsv   real ASAP-AES (12,976 essays)
├── scripts/
│   ├── evaluate.py           benchmark on the test split
│   └── fit_weights.py        refit Stage 7 weights on the dev split
├── static/index.html         web interface
├── results/                  evaluation outputs
└── legacy/                   the earlier Streamlit prototype (app.py, requirements.txt, setup_dataset.py)
```

`Auto_Evaluation_System/AES-Nova/` holds an earlier, separate build of the project. Nothing in the current app uses it.

The 500-row synthetic placeholder dataset is kept as `data/asap-aes/training_set_rel3.synthetic.tsv`.

---

## Deviations from the paper

| Spec | What this implementation does | Why |
|---|---|---|
| Holistic weights 0.30 / 0.25 / 0.20 / 0.15 / 0.10 | Uses weights refit by the paper's own procedure (0.80 / 0 / 0.10 / 0 / 0.10) | On this implementation the paper's weights score dev QWK 0.50 vs 0.73. WMD similarity has ~0 correlation with human scores on ASAP (the anchors are about education technology, a different topic), and pairwise correlates only ~0.33. |
| All three GNN heads trained on the overall score | Heads are also trained on real ASAP trait scores | Otherwise the three "traits" come out identical |
| Argumentative rubric weights | Normalised to sum to 1 | As written they sum to 1.10 |
| "5 errors per 100 words gets full credit" | Formula kept as written | Under the formula, 5 errors per 100 words scores **0**; the comment contradicts it |
| WMD via gensim | Exact WMD with POT on the same GloVe vectors | gensim has no wheels for Python 3.13+; `requirements.txt` installs it only on older Pythons |
| "although"/"while" listed as both CONTRAST and CONCESSION | Order kept, so CONTRAST wins | Relations are checked in the specified order |
| Example: 100% win rate → pairwise 9.5 | 100% → 10.0 | That is what S_pair = 2 + 8·win_rate gives |
| Training runs Stage 1 (GEC) per essay | Skipped during training | Grammar output isn't a GNN input, and running LanguageTool on 13k essays would take hours |
| S_xfer "transfer adjustment" | Pulls the score toward the closest ASAP prompt's mean, in proportion to (1 − confidence) | The spec doesn't define it numerically |

The paper's showcase numbers (6.4/C, CI [5.8, 7.4], batch QWK 0.381, and so on) came from a specific 626-word essay and a 66-essay batch that aren't in this repository, and the system was not tuned to reproduce them.

---

## Known limitations

- **The score is mostly the GNN.** With fitted weights, S_disc carries 80%, and the full pipeline is about on par with the GNN alone (QWK 0.741 vs 0.757). The other stages earn their place through explanation more than accuracy.
- **Anchors don't match ASAP topics.** The 5 anchors are about technology in education, which weakens WMD and pairwise on ASAP prompts. Topic-matched anchors per prompt would likely help.
- **Coherence has no direct supervision.** ASAP has no coherence trait; Sentence Fluency (72 test essays) is a rough proxy.
- **Weak prompts.** P1 and P8 score low QWK (~0.2).
- **Untested paths.** The Gemini paths (rubric, LLM judge, feedback) have not been verified against the live API in this build, and Kaggle download failed on this machine.
- **Rule-based components.** Argument roles and RST relations come from cue phrases, not a trained parser, so implicit arguments without signal words are missed.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Address already in use` on port 5000 | macOS AirPlay Receiver; use `PORT=5050 python app.py` |
| Page looks old or a button does nothing | Hard reload with **Cmd+Shift+R**, and restart `app.py` after code changes |
| Status shows `GEC: heuristic` | Install Java 17+ for LanguageTool |
| Status shows `GloVe: off` | Run `python setup_dataset.py` to download GloVe; WMD then falls back to MiniLM cosine |
| Status shows `GNN: untrained` | `models/graphsage_weights.pt` is missing; run `python train.py` |
| `train.py` exits saying the data looks synthetic | Run `setup_dataset.py`, or place the real `training_set_rel3.tsv` in `data/asap-aes/` |
| Gemini model errors | Set `GEMINI_MODEL` (default `gemini-2.0-flash`) and `GEMINI_API_KEY` in `.env` |
