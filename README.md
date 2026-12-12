# Bank Customer Churn Risk & Retention System

An end-to-end machine learning system for predicting retail bank customer churn, calibrating risk probabilities, optimizing retention campaign ROI, and serving per-account SHAP explanations through a local **FastAPI** inference service and **Streamlit** retention workbench.

The workflow splits heavy cross-validation, imbalance benchmarking, and calibration onto **Google Colab** (Python 3.13) while keeping local serving lightweight and millisecond-fast on a standard PC.

---

## System Architecture

```text
Google Colab (Training & Validation)
  Customer-Churn-Records.csv (10,000 x 18)
    -> Leakage & Synthetic Noise Removal (src/features.py)
    -> Stratified Split: 70% Train (7,000) / 15% Val (1,500) / 15% Test (1,500)
    -> 5-Fold Stratified CV Benchmark (Class Weights vs. In-Fold SMOTE)
    -> Isotonic Probability Calibration + Expected-Value ROI Threshold (Val)
    -> OS-Independent Artifact Export (preprocessor.joblib, xgb_model.ubj, calibrator.joblib)
                                      │
                                      ▼
Local PC (Inference, Workbench & Automated Tests)
  FastAPI (app/api.py)
    -> Pydantic schema validation + domain guards
    -> Calibrated churn probability + Risk Tier + Top 3 SHAP TreeExplainer drivers
    -> Endpoints: GET /health | POST /predict | POST /predict-batch
                                      │
                                      ▼
  Streamlit Retention Workbench (app/dashboard.py)
    -> Single-Account Assessment (ROI cutoff gauge, expected net benefit, SHAP bars)
    -> Portfolio Batch CSV Triage (Balance at Risk, projected ROI, filters, CSV export)
```

### Repository Structure

```text
customer_churn/
├── .streamlit/
│   └── config.toml                # Light banking workbench theme configuration
├── app/
│   ├── api.py                     # FastAPI inference service + SHAP TreeExplainer
│   └── dashboard.py               # Streamlit Customer Retention Workbench
├── data/
│   ├── raw/                       # Raw Kaggle CSV pulled via kagglehub (git-ignored)
│   └── sample_customers_batch.csv # 25-account realistic batch test portfolio
├── models/
│   ├── preprocessor.joblib        # Fitted ChurnFeatureEngineer + ColumnTransformer
│   ├── xgb_model.ubj              # OS-independent XGBoost model binary
│   ├── calibrator.joblib          # Fitted IsotonicRegression calibrator
│   ├── pipeline.joblib            # Unified scikit-learn Pipeline artifact
│   └── threshold_config.json      # Optimal 0.21 ROI cutoff, tiers, and test metrics
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory data analysis & target leakage audit
│   └── 02_experiments.ipynb       # Preprocessing, 5-fold CV, calibration, SHAP & export
├── src/
│   ├── ingest.py                  # Reproducible Kaggle dataset pull via kagglehub
│   └── features.py                # Shared feature engineering & ColumnTransformer module
├── tests/
│   ├── test_features.py           # Pipeline unit tests & zero-division edge cases
│   └── test_api.py                # FastAPI endpoint, schema, and artifact parity tests
├── pyproject.toml
├── requirements-colab.txt         # Core ML stack pinned 1-to-1 with Colab Python 3.13
└── requirements.txt               # Full local environment (core ML + FastAPI/Streamlit/pytest)
```

---

## Key Data, Leakage & Domain Findings (`01_eda.ipynb`)

1. **Target Imbalance:** Out of 10,000 customers, **2,038 (20.38%)** churned (`exited = 1`) and **7,962 (79.62%)** stayed (`exited = 0`).
2. **Severe Post-Event Leakage (`Complain`):** Cross-tabulating `complain` against `exited` revealed **99.86% exact agreement** ($r \approx 0.996$):

   | `complain` \ `exited` | Stayed (`0`) | Churned (`1`) | Total |
   | :--- | :---: | :---: | :---: |
   | **No Complaint (`0`)** | 7,952 | 4 | **7,956** |
   | **Complained (`1`)** | 10 | 2,034 | **2,044** |
   | **Total** | **7,962** | **2,038** | **10,000** |

   Because formal complaints in this dataset are logged concurrently with account closure, keeping `complain` yields an unusable post-hoc model (~99.9% accuracy) with no pre-churn warning window. It is explicitly dropped prior to modeling.
3. **Synthetic / Contradictory Columns Dropped:** `satisfaction_score` represents post-complaint resolution feedback ($r \approx -0.006$), while `card_type` and `points_earned` are populated for all **2,945 customers with `has_cr_card == 0`** and exhibit near-zero correlation with churn. Removing them along with administrative IDs (`row_number`, `customer_id`, `surname`) leaves **10 clean point-in-time banking predictors**.
4. **Behavioral Churn Drivers & Domain Caveat:**
   - **Geography:** Germany exhibits ~32.4% churn—roughly double France (~16.2%) and Spain (~16.7%).
   - **Activity & Age:** Inactive members churn at ~26.9% vs. ~14.3% for active members; churn peaks among ages 45–55.
   - **Deposit Balances:** ~36.2% of accounts hold a \$0 balance, while funded accounts (`balance > 0`) churn at a significantly higher rate (~24.1% vs. ~13.8%), making high-balance attrition costly.
   - **The `NumOfProducts` U-Curve:** Holding **2 products** is the bank's sticky retention sweet spot (**7.6% churn**, $n = 4,590$), compared to **27.7%** for 1 product ($n = 5,084$). At **3 products** ($n = 266$) and **4 products** ($n = 60$), historical churn spikes to **82.7%** and **100.0%**. In production governance, 3–4 product flags reflect over-bundling/fee fatigue as well as small tail sample sizes ($3.3\%$ of accounts).

---

## Feature Pipeline & Zero Train-Serve Skew (`src/features.py`)

All transformations live inside a single importable module (`src.features`) shared across Colab and FastAPI:
- **`ChurnFeatureEngineer`** computes four domain features with strict zero-division guards (`tenure = 0` or `estimated_salary = 0`):
  - `balance_to_salary = balance / max(estimated_salary, 1.0)`
  - `tenure_by_age = tenure / max(age, 18.0)`
  - `products_per_tenure = num_of_products / max(tenure + 1.0, 1.0)`
  - `is_zero_balance = int(balance == 0.0)`
- **`ColumnTransformer`** applies median imputation + `StandardScaler` to 9 continuous features, most-frequent imputation to 3 binary flags, and `OneHotEncoder(handle_unknown="ignore")` to `geography` and `gender`, producing **17 clean model features**.

---

## Model Benchmarking (`02_experiments.ipynb`)

Evaluated on the **7,000-row Stratified Train split** via **5-Fold Stratified Cross-Validation**, comparing cost-sensitive class weights (`class_weight="balanced"` / `scale_pos_weight`) against **SMOTE** applied strictly inside each CV fold (`imblearn.pipeline.Pipeline`):

| Rank | Candidate | 5-Fold CV PR-AUC | 5-Fold CV ROC-AUC |
| :---: | :--- | :---: | :---: |
| **1** | **XGBoost (Balanced)** | **0.6815** | **0.8485** |
| 2 | XGBoost (SMOTE) | 0.6761 | 0.8474 |
| 3 | LightGBM (Balanced) | 0.6748 | 0.8411 |
| 4 | LightGBM (SMOTE) | 0.6639 | 0.8370 |
| 5 | Random Forest (Balanced) | 0.6584 | 0.8483 |
| 6 | Random Forest (SMOTE) | 0.6456 | 0.8433 |
| 7 | Logistic Regression (SMOTE) | 0.4586 | 0.7579 |
| 8 | Logistic Regression (Balanced) | 0.4520 | 0.7586 |

*Key Takeaway:* Non-linear tree ensembles substantially outperform linear baselines (+0.22 PR-AUC) because churn varies non-monotonically with `num_of_products` and `age`. Cost-sensitive weighting (`Balanced`) consistently outperformed synthetic oversampling (`SMOTE`) across all tree models.

---

## Probability Calibration & Retention ROI

### Calibration Trade-Offs (1,500-Row Validation Split)
Because `scale_pos_weight` inflates raw predicted probabilities toward 0.50+, post-hoc calibration was fitted on the disjoint Validation set using `FrozenEstimator(base_xgb)`:
- **Raw Uncalibrated XGBoost Brier Score:** `0.1398`
- **Platt Scaling (`sigmoid`) Brier Score:** `0.1028`
- **Isotonic Regression (`isotonic`) Brier Score:** **`0.0972`** *(Selected — 30.5% error reduction)*

*Trade-off note:* Isotonic calibration fits a non-parametric monotonic step function, mapping nearby raw model scores into honest empirical probability buckets rather than smooth sigmoid curves, achieving superior calibration accuracy on the 1,500-account validation set.

### Expected-Value Thresholding & Unbiased Test Performance (1,500-Row Test Split)
Using realistic retail retention economics—**\$50** outreach cost per targeted account, **\$500** annual value per retained customer, and a **40%** campaign save rate—the expected net benefit of intervening is positive once churn risk exceeds `50 / (0.40 * 500) = 0.25` theoretically, and empirically peaked at **`0.21` (21%)** on the Validation set.

| Metric (1,500 Untouched Test Accounts) | Result |
| :--- | :---: |
| **Test ROC-AUC** | **0.8930** |
| **Test PR-AUC** | **0.7247** |
| **Test Brier Score** | **0.0926** |
| **Net Profit @ Default `0.50` Cutoff** | \$21,850 |
| **Net Profit @ Optimal `0.21` ROI Cutoff** | **\$25,400 (+\$3,550 / +16.2%)** |

---

## Cross-OS Serialization Note (Linux Colab -> Windows PC)

Pickling `XGBClassifier` directly inside `joblib` across Linux (Colab) and Windows can trigger C++ buffer deserialization errors (`XGBoostError: input stream corrupted`). To guarantee cross-platform reliability, the XGBoost booster is exported in its native Universal Binary JSON format (`models/xgb_model.ubj`) alongside pure `scikit-learn` `models/preprocessor.joblib` and `models/calibrator.joblib` (with a synchronized local `models/pipeline.joblib`).

---

## Quickstart (Local PC — Windows PowerShell)

### 1. Environment Setup
```powershell
uv python install 3.13
uv venv .venv --python 3.13
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

### 2. Run Automated Unit & API Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Launch the FastAPI Inference Service (Terminal 1)
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app --reload
```
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 4. Launch the Streamlit Retention Workbench (Terminal 2)
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```
- Test single accounts interactively or load `data/sample_customers_batch.csv` in the **Portfolio Batch Scoring** tab.
