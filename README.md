# Universal Customer Churn & Retention Workbench (V2)

An end-to-end **multi-domain churn intelligence platform** featuring automated post-event target leakage detection, post-hoc probability calibration, expected-value ROI thresholding, per-account SHAP attributions, a **FastAPI** multi-domain service, and an enterprise **Streamlit** retention workbench.

Ships preloaded with a Colab-trained **Retail Banking** flagship model (`ROC-AUC 0.893`, `PR-AUC 0.725`, `Brier 0.093`) and includes an on-device **Mini-AutoML Studio** that trains, calibrates, and generates interactive simulators and batch triage tools for **any subscription or customer CSV** (e.g., Spotify streaming, SaaS, Telecom, E-commerce) in seconds.

---

## Platform Capabilities

1. **Multi-Domain Model Registry (`src/universal.py` & `models/domains/<domain_id>/`):**
   - Preloads **Retail Banking** out of the box and registers unlimited custom user-trained domain packs (`preprocessor.joblib`, `xgb_model.ubj`, `calibrator.joblib`, `domain_config.json`).
2. **Automated Hygiene, ID & Post-Event Leakage Scanner (`inspect_dataset`):**
   - Parses flexible 2-class targets (`0/1`, `True/False`, `"Yes"/"No"`, `"Cancelled"/"Active"`).
   - Auto-excludes administrative identifiers/PII (`user_id`, `customer_id`, `email`, primary keys) and constant columns.
   - Automatically flags and blocks **post-event target leakage** across both numeric features (single-feature `ROC-AUC >= 0.95` or `|r| >= 0.90`, such as banking `Complain` at `AUC = 0.998`) and categorical features (smoothed leave-one-out empirical-Bayes AUC, such as `exit_survey_submitted` at `AUC = 0.987`).
3. **On-Device Universal Auto-Trainer & Calibrator (`src/trainer.py`):**
   - Executes a leakage-free `70 / 15 / 15` stratified split, builds a dynamic `ColumnTransformer`, fits cost-sensitive `XGBoost (Balanced)`, selects between **Isotonic** and **Platt (`sigmoid`)** calibration on Validation Brier score, sweeps expected-value ROI cutoffs, and exports holdout test metrics + global SHAP attributions.
4. **4-Tab Enterprise Streamlit Workbench (`app/dashboard.py`):**
   - **Account Simulator:** Dynamically renders domain-specific dropdowns, toggles, sliders, 1-click scenario presets, dual-marker ROI gauge, expected net benefit KPIs, and directional Top 3 SHAP bars.
   - **Portfolio Batch Triage:** Domain-validated CSV upload (with 1-click Banking & Spotify sample cohorts + downloadable CSV templates), At-Risk Value & Projected Net ROI cards, 3 Altair cohort charts, outreach capacity Top-N slider, and prioritized CSV export.
   - **Train New Domain:** Guided 3-step Mini-AutoML studio with live leakage warnings, feature selection, custom unit economics, holdout scorecard, and 1-click domain activation.
   - **Model Governance:** Global SHAP attribution charts, blocked leakage audit trails, and cross-domain registry comparison.

---

## Multi-Domain FastAPI Reference (`app/api.py`)

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /health` | Service health, registered domain IDs, default threshold, and SHAP status |
| `GET /domains` | Lists all registered domains and full UI/feature schemas |
| `GET /domains/{domain_id}` | Returns `domain_config.json` for a specific domain |
| `POST /domains/inspect` | Audits an uploaded CSV for IDs, target balance, and suspected leakage |
| `POST /domains/train` | Trains, calibrates, and registers a new domain model pack over HTTP |
| `POST /domains/{domain_id}/predict` | Dynamic schema-validated single-account prediction + top 3 SHAP drivers |
| `POST /domains/{domain_id}/predict-batch` | Vectorized batch scoring for any registered domain |
| `DELETE /domains/{domain_id}` | Removes a custom user-trained domain (protects built-in `retail_banking`) |
| `POST /predict`, `POST /predict-batch` | V1 backward-compatible endpoints for `retail_banking` |

---

## Flagship Retail Banking Benchmark Summary (`notebooks/`)

- **Leakage Discovery (`01_eda.ipynb`):** `Complain` matched `Exited` on **9,986 / 10,000 rows** ($r \approx 0.996$); dropped alongside IDs and synthetic credit-card columns (`satisfaction_score`, `card_type`, `points_earned`).
- **5-Fold Stratified CV Winner (`02_experiments.ipynb`):** `XGBoost (Balanced)` (`PR-AUC = 0.6815`, `ROC-AUC = 0.8485`), outperforming `SMOTE`, `LightGBM`, `Random Forest`, and `Logistic Regression`.
- **Isotonic Calibration & ROI Cutoff (1,500-Row Untouched Test Set):**
  - Validation Brier score reduced from `0.1398` (raw) to `0.0972` (`0.0926` on Test).
  - **Test ROC-AUC:** `0.8930` | **Test PR-AUC:** `0.7247`.
  - **Optimal `0.21` ROI Cutoff** (\$50 outreach cost, \$500 saved value, 40% save rate): **\$25,400** net profit vs. **\$21,850** at `0.50` (**+\$3,550 / +16.2%**).

---

## Quickstart (Windows PowerShell)

```powershell
# 1. Setup Python 3.13 virtual environment
uv python install 3.13
uv venv .venv --python 3.13
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 2. Run full 21-test automated pytest suite (V1 + V2 Universal AutoML)
.\.venv\Scripts\python.exe -m pytest -v

# 3. Preview CLI Auto-Trainer walkthrough on the 1,500-row Spotify dataset
.\.venv\Scripts\python.exe -m src.trainer

# 4. Start FastAPI Multi-Domain Server (Terminal 1)
.\.venv\Scripts\python.exe -m uvicorn app.api:app --reload

# 5. Launch Universal Customer Retention Workbench (Terminal 2)
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```
