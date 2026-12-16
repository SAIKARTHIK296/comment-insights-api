# `comment-insights-api`

[![Python](https://img.shields.io/badge/Python-3.13.3-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-python%3A3.13--slim-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/pytest-70%20passed-2ea44f?logo=pytest&logoColor=white)](#testing--evaluation)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-5%2F5%20PASS-brightgreen)](#verification-scorecard)

A **stateless, CPU-optimized Python & FastAPI NLP microservice** for multilingual healthcare patient feedback analytics. Designed to sit behind a core hospital platform, it processes raw patient comments in real time—returning complaint themes, redacted text, usefulness scores, language tags, and department spike alerts—with zero database persistence and zero external LLM API costs.

---

## Key Capabilities

1. **Multilingual Theme and Sentiment Tagging (`POST /v1/themes`):** Multi-label classification across 11 hospital service topics, each with positive or negative sentiment (22 topic-sentiment tags). Contrast-clause splitting helps identify both praise and complaints in mixed comments.
2. **Regional PII Redaction (`POST /v1/redact`):** Hybrid Regex + Verhoeff checksum + `spaCy` NER engine masking names, India/UAE/Saudi phone numbers, emails, MRN/UHIDs, Emirates IDs, Iqama numbers, and Aadhaar numbers while protecting ordinary hospital terms (`OPD`, `Room 304`, `INV-884210`).
3. **Scored Comment Quality Filter (`POST /v1/comment-quality`):** Deterministic rule cascade filtering junk (`""`, `"ok"`, `"nil"`, `"12345"`, `"asdfghjkl"`, lone emojis) and scoring actionable feedback (`0.0–1.0`).
4. **Department Spike & Anomaly Alerts (`POST /v1/anomalies`):** Day-type stratified rolling **Median + MAD** detector (28-day weekdays vs. 56-day Sundays) with a **Poisson upper-tail guard** for low-volume departments and automatic `skippedSeries` reporting for short histories (`< 14` days).
5. **5-Language Detection (Integrated):** Instant Unicode script routing (`ml`, `hi`, `ar`) combined with a trained ML classifier (`lang_v1.0.0.pkl`) separating Latin-script English (`en`) from Manglish (`manglish`).
6. **Production Engineering Essentials:** Mandatory Bearer token auth, `/health` model metadata, non-blocking `run_in_threadpool` CPU offload, `X-Request-ID` & `X-Process-Time-Ms` tracing headers, 70 `pytest` tests, and a hardened non-root Docker container.

---

## System Architecture

```mermaid
flowchart LR
    Client["Core Hospital Backend / Swagger UI<br/>(Bearer API_TOKEN)"] --> Middleware["Observability Middleware<br/>(X-Request-ID & Latency)"]
    Middleware --> Auth{"Bearer Auth<br/>(/v1/* routes)"}
    Middleware --> Health["GET /health<br/>(Public)"]
    Auth --> Schema["Pydantic v2 Validation<br/>(Batch Caps)"]
    Schema --> Pool["run_in_threadpool<br/>(Non-Blocking CPU)"]
    Pool --> T["ThemeEngine<br/>(themes_v2.0.1.pkl)"]
    Pool --> R["RedactionEngine<br/>(Regex + Verhoeff + spaCy)"]
    Pool --> Q["QualityEngine<br/>(Deterministic Scorer)"]
    Pool --> A["AnomalyEngine<br/>(Median/MAD + Poisson)"]
    T -.-> L["LanguageDetector<br/>(Unicode + lang_v1.0.0.pkl)"]
    Q -.-> L
```

---

## Tools & Tech Stack

| Category | Tools & Libraries | Role in System |
| :--- | :--- | :--- |
| **Core Runtime** | Python `3.13.3` | Runtime environment aligned across local dev, `.pkl` artifacts, and Docker |
| **API & Serving** | FastAPI, Uvicorn, Starlette, Pydantic v2 | Async REST routing, Swagger UI (`/docs`), threadpool offload, strict schema validation |
| **Machine Learning** | Sentence Transformers, `scikit-learn`, `joblib`, NumPy | Multilingual sentence embeddings, v2 one-vs-rest classifier, v3 calibrated topic/sentiment heads, Median/MAD & Poisson math |
| **NLP & Entity Extraction** | `spaCy` (`en_core_web_sm`), NLTK (`punkt_tab`) | `PERSON` Named Entity Recognition, sentence & clause tokenization |
| **Testing & QA** | `pytest`, `httpx` / `TestClient` | 70 automated unit, auth, startup-guard, and edge-case integration tests |
| **Containerization** | Docker (`python:3.13-slim`), `HEALTHCHECK` | Non-root (`appuser`) production image; the sentence encoder needs a cache mount or network access |
| **Data Utilities** | `openpyxl` / `pandas` (`scripts/excel_to_csv.py`) | Offline Excel-to-CSV preparation (header detection & merged-cell forward-fill) |

---

## Verification Scorecard

All 6 tasks pass their target benchmarks on held-out synthetic test suites:

| Task | Evaluation Command | Target | Achieved | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Task 1: Themes + sentiment** | `python eval/eval_themes.py --csv data/heldout/themes_sentiment_test.csv` | Macro-F1 $\ge 0.750$ | **Macro-F1 = `0.772`** (Micro-F1 = `0.813`, 443 synthetic rows) | **PASS** |
| **Task 2: PII Redaction** | `python eval/eval_redact.py --csv data/heldout/redact_test_500.csv` | Recall $\ge 98\%$, FA $< 2\%$ | **Recall = `99.13%`**, **FA = `0.15%`** | **PASS** |
| **Task 3: Quality Filter** | `python eval/eval_quality.py --csv data/heldout/quality_test_200.csv` | Full rule coverage | **Acc = `100.00%`**, **FA = `0.00%`** | **PASS** |
| **Task 4: Spike Alerts** | `python eval/eval_anomalies.py --csv data/heldout/anomalies_test_1080.csv` | Recall $\ge 90\%$, FA/90d $\le 1.0$ | **Recall = `100.00%`** (`20/20`), **FA/90d = `0.68`** | **PASS** |
| **Task 5: Language** | `python eval/eval_language.py --csv data/heldout/language_test_250.csv` | Accuracy $\ge 95.00\%$ | **Accuracy = `100.00%`** (`250/250`) | **PASS** |
| **Task 6: Engineering** | `python -m pytest -v` | All tests pass | **`70/70` passed** | **PASS** |

---

## Repository Structure

```text
comment-insights-api/
├── app/
│   ├── main.py           # FastAPI app, lifespan model loading, middleware, routes
│   ├── auth.py           # Mandatory Bearer API_TOKEN guard & startup validation
│   ├── schemas.py        # Pydantic v2 request/response contracts & batch limits
│   ├── constants.py      # 13 canonical themes & shared constants
│   ├── text_utils.py     # Hospital emoji/slang normalization & clause splitting
│   ├── language.py       # Unicode script router + English/Manglish ML classifier
│   ├── themes.py         # Versioned v2/v3 ThemeEngine with clause-level sentiment
│   ├── redact.py         # Hybrid Regex + Verhoeff checksum + spaCy NER engine
│   ├── quality.py        # Deterministic junk filter & qualityScore calculator
│   └── anomalies.py      # Day-type Median/MAD + Poisson spike detector
├── generators/           # Synthetic training & held-out dataset generators (gen_*.py)
├── training/             # Offline ML trainers (train_themes.py, train_lang.py)
├── models/               # Versioned artifacts (v2/v3 themes and language model)
├── eval/                 # Standalone CLI evaluation harnesses (eval_*.py)
├── scripts/              # Offline utilities and themes_pipeline/ preparation, training, evaluation
├── tests/                # Automated pytest suite
├── Dockerfile            # Hardened python:3.13-slim non-root container
└── requirements.txt      # Pinned Python dependencies
```

---

## Quick Start

### Option 1: Run with Docker (Recommended)

```powershell
Set-Location "C:\Users\91910\OneDrive\Desktop\Comment Insights Service\comment-insights-api"
docker build -t comment-insights-api .
docker run -d --rm --name comment-insights-api -p 8000:8000 -e API_TOKEN=dev-secret-token -e MODEL_VERSION=v3.0.1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -v "${env:USERPROFILE}\.cache\huggingface:/home/appuser/.cache/huggingface:ro" comment-insights-api
Invoke-RestMethod http://127.0.0.1:8000/health
docker logs comment-insights-api
docker stop comment-insights-api
```

Open **`http://localhost:8000/docs`** in your browser. Click **Authorize** and enter **`dev-secret-token`**. The mounted Hugging Face cache lets the container load the encoder without downloading it again. If the cache is unavailable, remove the cache mount and both offline environment flags so the container can download the encoder.

### Option 2: Run Locally (Python `.venv`)

```powershell
# 1. Go to the project and create a Python 3.13 virtual environment
Set-Location "C:\Users\91910\OneDrive\Desktop\Comment Insights Service\comment-insights-api"
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# 2. Install CPU PyTorch, Python dependencies, and NLP assets
python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab

# 3. Start the API with the current default model (v2.0.1)
$env:API_TOKEN = "dev-secret-token"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

To use the available v3 artifact, set `$env:MODEL_VERSION = "v3.0.1"` before starting Uvicorn. If the encoder model is already cached, set `$env:HF_HUB_OFFLINE = "1"` and `$env:TRANSFORMERS_OFFLINE = "1"` as well.

---

## API Reference

All `/v1/*` endpoints require `Authorization: Bearer <API_TOKEN>`. `GET /health` is public.

| Method | Endpoint | Purpose | Batch Limit |
| :--- | :--- | :--- | :---: |
| `GET` | `/health` | Service health & loaded model versions | — |
| `POST` | `/v1/themes` | Multi-label complaint themes + language detection | `1–500` items |
| `POST` | `/v1/redact` | Regional PII redaction + character spans | `1–500` items |
| `POST` | `/v1/comment-quality` | Junk filtering + `qualityScore` + language | `1–500` items |
| `POST` | `/v1/anomalies` | Daily department complaint spike alerts | `1–5000` points |

### 13 Supported Topics, Each With Positive or Negative Sentiment
`waiting time` · `staff behaviour` · `doctor communication` · `clinical care` · `nursing care` · `physiotherapy and rehabilitation` · `billing and insurance` · `cleanliness` · `food` · `facilities and parking` · `appointments` · `reports and lab` · `pharmacy`

### Sample Request (`POST /v1/themes`)
```json
[
  { "id": "t1", "text": "Doctor explained everything nicely, but pharmacy wait was 2 hours." },
  { "id": "t2", "text": "ഡോക്ടർ എല്ലാം വളരെ വ്യക്തമായി പറഞ്ഞു തന്നു." }
]
```

Each result theme includes its topic, sentiment, and confidence. For example:

```json
{
  "name": "nursing care",
  "sentiment": "positive",
  "confidence": 0.9445
}
```

---

## Testing & Evaluation

```powershell
# In a separate PowerShell window, from the project directory:
Set-Location "C:\Users\91910\OneDrive\Desktop\Comment Insights Service\comment-insights-api"
.\.venv\Scripts\Activate.ps1

# Run all 70 unit and integration tests
python -m pytest -v

# Generate synthetic theme training and held-out datasets
python generators/gen_themes.py --split train
python generators/gen_themes.py --split heldout

# Train the current theme and sentiment model
python training/train_themes.py
python training/train_lang.py

# Run all 5 benchmark evaluation gates
python eval/eval_themes.py --csv data/heldout/themes_sentiment_test.csv
python eval/eval_redact.py --csv data/heldout/redact_test_500.csv
python eval/eval_quality.py --csv data/heldout/quality_test_200.csv
python eval/eval_anomalies.py --csv data/heldout/anomalies_test_1080.csv
python eval/eval_language.py --csv data/heldout/language_test_250.csv
```

### Versioned Theme Model Pipeline

The v3 theme score combines the topic probability and the sentiment probability for each clause. Prepare comments in a local secure directory; the script redacts detected personal data before writing its output. Its gold set is a review queue, not labeled evaluation truth, until reviewers approve topic and sentiment labels.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python scripts/themes_pipeline/01_prepare_safe_dataset.py --input "C:\path\to\dataset.csv" --output-dir "C:\secure\themes_pipeline_v3" --gold-size 450
```

After human review, set `annotation_status` to `approved` and fill `theme_labels` using values such as `positive::clinical care|positive::physiotherapy and rehabilitation`. Generate synthetic training rows and combine them with the reviewed training pool, keeping the gold file separate:

```powershell
python generators/gen_themes.py --split train --out data/generated_train/themes_sentiment_train_v3.0.1.csv
python scripts/themes_pipeline/03_train_and_calibrate.py --train-csv data/generated_train/themes_sentiment_train_v3.0.1.csv --annotated-csv "C:\secure\themes_pipeline_v3\reviewed_training_pool.csv" --gold-csv "C:\secure\themes_pipeline_v3\gold_evaluation_set.csv" --version v3.0.1
python scripts/themes_pipeline/02_evaluate_model.py --gold-csv "C:\secure\themes_pipeline_v3\gold_evaluation_set.csv" --version v2.0.1 --output-json eval/themes_v2_metrics.json --training-pool-csv "C:\secure\themes_pipeline_v3\unlabeled_training_pool.csv"
python scripts/themes_pipeline/02_evaluate_model.py --gold-csv "C:\secure\themes_pipeline_v3\gold_evaluation_set.csv" --version v3.0.1 --output-json eval/themes_v3_metrics.json --training-pool-csv "C:\secure\themes_pipeline_v3\unlabeled_training_pool.csv"
python scripts/themes_pipeline/04_compare_models.py --baseline-json eval/themes_v2_metrics.json --candidate-json eval/themes_v3_metrics.json
```

Use the v3 artifact by setting `$env:MODEL_VERSION = "v3.0.1"` before starting the API. The provided `dataset.csv` has an overall sentiment label and rating but no topic annotations, so it must not be used as gold theme truth until manually labeled.

---

## Data Privacy & Security

* **Data Handling:** Committed training fixtures use synthetic examples. The real-data preparation script writes only redacted comments, but its entity detector can miss personal data, so keep its output in a controlled local directory and review it before sharing.
* **Stateless by Design:** No request payloads, comments, or redacted spans are logged or persisted.
* **Fail-Fast Boot:** The container refuses to start if `API_TOKEN` is missing or any `.pkl` model artifact is absent.
* **Least-Privilege Container:** Runs under a dedicated non-root Linux user (`appuser`) with OS security upgrades applied at build time.

---

## Author

**K A Venkata Sai Karthik** — Software Engineer Intern, BestDoc Technologies
