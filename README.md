# Universal Customer Churn & Retention Workbench

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://universal-churn-workbench1.streamlit.app/)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Multi--Domain%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/pytest-21%20passing-2EA44F)](tests/)

An end-to-end **multi-domain customer churn intelligence platform** that combines automated post-event target leakage detection, post-hoc probability calibration, expected-value ROI thresholding, per-account SHAP explainability, a **FastAPI** inference/training service, and a modular **Streamlit** workbench.

Ships preloaded with a Colab-benchmarked **Retail Banking** flagship model (`ROC-AUC 0.893`, `PR-AUC 0.725`, `Brier 0.093`) and **Spotify Streaming** demo, plus a guided **5-step Mini-AutoML Studio** that trains, calibrates, and deploys interactive simulators and batch triage tools for **any historical customer CSV** in seconds.

---

## Live Demo

Try the live application (no setup required):
**https://universal-churn-workbench1.streamlit.app/**

---

## Architecture & Folder Structure

```text
universal-churn-workbench/
├── .streamlit/
│   └── config.toml                 # Light SaaS theme & toolbar config
├── app/
│   ├── api.py                      # Multi-domain FastAPI service (V1 + V2 endpoints)
│   ├── dashboard.py                # Thin Streamlit entry point
│   └── ui/                         # Modular UI (pages/, components, state, styles, API client)
├── src/
│   ├── features.py                 # Leakage-free feature engineering & ColumnTransformer
│   ├── universal.py                # DomainRegistry, ID/PII & leakage scanner
│   └── trainer.py                  # Universal XGBoost Auto-Trainer, calibrator & ROI sweep
├── scripts/
│   ├── ingest.py                   # KaggleHub dataset downloader
│   ├── generate_samples.py         # Synthetic Spotify dataset generator
│   └── start.sh                    # Docker entrypoint (FastAPI + Streamlit)
├── models/domains/                 # Self-contained domain packs (.ubj, .joblib, domain_config.json)
├── data/samples/                   # Ready-to-test sample CSV cohorts
├── notebooks/                      # Colab EDA (01_eda.ipynb) & CV benchmarks (02_experiments.ipynb)
└── tests/                          # 21 automated pytest unit & API integration tests
```

### Key ML Engineering Highlights
- **Automated Leakage Audit:** Detects post-event leakage across both numeric (`ROC-AUC >= 0.95` / `|r| >= 0.90`, e.g., banking `Complain` at `99.86%` match) and categorical features (smoothed leave-one-out empirical-Bayes AUC), plus ID/PII and constant columns.
- **Zero Train–Serve Skew:** Feature transformations live inside serialized `ColumnTransformer` pipelines (`src/features.py` & `src/trainer.py`), with OS-independent XGBoost UBJSON (`.ubj`) exports.
- **Probability Calibration & ROI Thresholding:** Selects between Isotonic and Platt (`sigmoid`) calibration via Validation Brier score, then replaces the arbitrary `0.50` cutoff with an expected-value retention threshold (`0.21` on Retail Banking → **+$3,550 / +16.2%** holdout net profit lift).
- **Per-Account Explainability:** Real-time `shap.TreeExplainer` top-3 directional risk drivers on both single-account simulations and batch triage.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **ML & Explainability** | `XGBoost`, `LightGBM`, `scikit-learn`, `imbalanced-learn`, `SHAP`, `joblib` |
| **Backend API** | `FastAPI`, `Uvicorn`, `Pydantic v2`, `httpx` |
| **Frontend Workbench** | `Streamlit`, `Altair`, `Pandas`, `NumPy` |
| **Testing & Packaging** | `pytest`, `uv`, `Docker`, `Streamlit Community Cloud` |

---

## Setup & Installation

```powershell
# 1. Clone the repository
git clone https://github.com/aouamimarouan/Universal-Churn-Workbench.git
cd Universal-Churn-Workbench

# 2. Create a Python 3.13+ virtual environment and install dependencies
uv venv .venv --python 3.13
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 3. (Optional) Copy environment template
Copy-Item .env.example .env

# 4. Run the 21-test automated test suite
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Usage

### Local Development (FastAPI + Streamlit)
```powershell
# Terminal 1 — Start FastAPI backend (Swagger docs at http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Start Streamlit workbench (http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

### Docker (Single Container)
```bash
docker build -t universal-churn-workbench .
docker run -p 7860:7860 universal-churn-workbench
```

### Core API Endpoints
| Method & Endpoint | Description |
| :--- | :--- |
| `GET /health` | Service health, registered domains, active threshold & SHAP status |
| `GET /domains` | List all registered domains and dynamic UI schemas |
| `GET /domains/{domain_id}` | Full `domain_config.json` metadata & metrics for a domain |
| `POST /domains/inspect` | Run automated ID/PII & target leakage audit on an uploaded CSV |
| `POST /domains/train` | Train, calibrate, and register a new domain model pack |
| `POST /domains/{domain_id}/predict` | Single-account calibrated risk score + top-3 SHAP drivers |
| `POST /domains/{domain_id}/predict-batch` | Vectorized batch scoring for any registered domain |
| `DELETE /domains/{domain_id}` | Remove a custom user-trained domain (protects `retail_banking`) |
| `POST /predict`, `POST /predict-batch` | V1 backward-compatible endpoints for `retail_banking` |
