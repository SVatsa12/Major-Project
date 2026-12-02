# Regulatory Policy Verification of Social Media Applications

An automated statutory compliance auditing system that evaluates public policy documents of six consumer digital platforms operating in India (**WhatsApp**, **Meta**, **Telegram**, **Snapchat**, **Google**, and **YouTube**) against three Indian legal frameworks: the **Digital Personal Data Protection Act, 2023 (DPDP Act 2023)**, the **Digital Personal Data Protection Rules, 2025 (DPDP Rules 2025)**, and the **Information Technology Act, 2000 (IT Act 2000)**.

---

## Key Features

- **Statutory Taxonomy:** Consolidates Indian statutory mandates into **38 canonical rules** across **3 Acts** (`DPDP_ACT_2023`, `DPDP_RULES_2025`, `IT_ACT_2000`) and **11 categories** in [`corpus/dpdp_taxonomy_final.json`](corpus/dpdp_taxonomy_final.json).
- **Hybrid Corpus Construction (`qwen3:8b` + Manual Annotation):** Bootstraps **771** extracted platform policy clauses using local **Ollama (`qwen3:8b`)** with structured JSON output, keyword gating, and `all-MiniLM-L6-v2` semantic fallback ([`src/labeling/label_policy_clauses.py`](src/labeling/label_policy_clauses.py)), supplemented by **55 manually annotated clauses** (`INGESTED*`) to form the **826-clause** corpus.
- **Three-Class Classifier:** Context-conditioned `all-MiniLM-L6-v2` embeddings (384-d) concatenated with 8 engineered actionability features (392-d total, `RobustScaler`) and a class-balanced multinomial `LogisticRegression` head (`Compliant`, `Partially Compliant`, `Not Addressed`).
- **Platform Scorecards:** Generates platform rankings, act-by-act compliance matrices, and category gap analyses in [`reports/`](reports/).
- **Web Dashboard:** Interactive React + Vite + Tailwind CSS dashboard in [`frontend/`](frontend/).
- **Prediction API:** FastAPI service in [`src/api/server.py`](src/api/server.py) combining [`models/predict_gate_v2.joblib`](models/predict_gate_v2.joblib) and [`models/context_classifier.joblib`](models/context_classifier.joblib) for real-time clause evaluation.

---

## Architecture

### 1. Offline Pipeline

```mermaid
flowchart TB
  subgraph Statutory side
    A[Government acts<br/>8 statutory documents] --> B[Clause extraction<br/>PyMuPDF, python-docx, OCR]
    B --> C[Taxonomy generation<br/>qwen3:8b, dedup at 0.85]
    C --> D[Statutory taxonomy<br/>38 rules, 3 Acts]
  end
  subgraph Platform side
    E[Platform policy documents<br/>89 documents, 6 platforms] --> F[Extraction and filtering]
    F --> G[Candidate rule selection<br/>keywords + MiniLM fallback]
  end
  D --> G
  G --> H[LLM labelling<br/>qwen3:8b, 771 clauses]
  H --> I[Labelled corpus<br/>826 clauses: 771 qwen3:8b + 55 manual]
  I --> J[Classifier training<br/>MiniLM + 8 features + LR]
  I --> K[Report card<br/>scores per platform and Act]
  J --> L[(context_classifier.joblib)]
  K --> M[(reports/)]
```

*Exported diagram assets:* [`docs/architecture/offline_pipeline.svg`](docs/architecture/offline_pipeline.svg) | [`docs/architecture/offline_pipeline.png`](docs/architecture/offline_pipeline.png)

### 2. Web Dashboard & Prediction Service

```mermaid
flowchart LR
  UI[React dashboard<br/>Vite + Tailwind] --> API
  subgraph API [FastAPI backend, port 8000]
    R[Report endpoints<br/>/api/rankings, /api/statutory-matrix, /api/metrics]
    P[Prediction service<br/>/api/predict, /api/health]
  end
  R --> M[(reports/)]
  P --> Gate{Gate v2<br/>addresses a rule?}
  Gate -- yes --> Rule[Select statutory rule]
  Gate -- no --> Gen[General Policy mandate]
  Rule --> Input[Build model input<br/>context + 8 features]
  Gen --> Input
  Input --> Model[MiniLM + logistic regression]
  Model --> Thr[Threshold decision<br/>tau_c 0.55, tau_p 0.40]
  Thr --> Resp[JSON: verdict, probabilities, rule]
  P --> L[(context_classifier.joblib)]
  Gate --> G2[(predict_gate_v2.joblib)]
```

*Exported diagram assets:* [`docs/architecture/web_and_prediction.svg`](docs/architecture/web_and_prediction.svg) | [`docs/architecture/web_and_prediction.png`](docs/architecture/web_and_prediction.png)

---

## Pipeline Stages

1. **Government Act Clause Extraction** — [`src/extraction/extract_government_clauses.py`](src/extraction/extract_government_clauses.py)
   Extracts clauses page-by-page from the 8 statutory PDF/DOCX documents in `datasets/GovernmentActs/` using PyMuPDF, `python-docx`, and optional Tesseract OCR (`--ocr`).
2. **Government Clause Filtering** — [`src/filtering/filter_government_clauses.py`](src/filtering/filter_government_clauses.py)
   Applies recall-first triage and duplicate metadata tagging to `datasets/GovernmentActs/government_clauses.json`.
3. **Statutory Taxonomy Generation & Consolidation** — [`src/taxonomy/generate_taxonomy.py`](src/taxonomy/generate_taxonomy.py), [`src/taxonomy/triage_by_act.py`](src/taxonomy/triage_by_act.py), [`src/taxonomy/consolidate_taxonomy.py`](src/taxonomy/consolidate_taxonomy.py)
   Synthesizes candidate rules with `qwen3:8b`, deduplicates at cosine threshold `0.85`, and consolidates into the 38-rule benchmark in [`corpus/dpdp_taxonomy_final.json`](corpus/dpdp_taxonomy_final.json).
4. **Platform Policy Clause Extraction** — [`src/extraction/extract_social_media_clauses.py`](src/extraction/extract_social_media_clauses.py)
   Extracts policy clauses across the 6 platform folders (`Google`, `Meta`, `Snapchat`, `Telegram`, `WhatsApp`, `Youtube`) in `datasets/SocialMediaPolicies/`.
5. **Platform Clause Filtering** — [`src/filtering/filter_social_media_clauses.py`](src/filtering/filter_social_media_clauses.py)
   Removes boilerplate navigation/header artifacts and produces `datasets/SocialMediaPolicies/social_media_clauses_for_labeling.csv`.
6. **LLM-Assisted Labelling & Manual Completion** — [`src/labeling/label_policy_clauses.py`](src/labeling/label_policy_clauses.py)
   Selects candidate statutory rules via `CATEGORY_KEYWORD_MAP` + `all-MiniLM-L6-v2` semantic fallback, labels the initial **771** clauses via Ollama (`qwen3:8b`), and merges **55** manually annotated clauses (`INGESTED*`) into the **826-clause** [`corpus/labeled_clauses_bootstrap.csv`](corpus/labeled_clauses_bootstrap.csv).
7. **Classifier Training & Cross-Validation** — [`src/training/feature_extraction.py`](src/training/feature_extraction.py), [`src/training/train_classifier.py`](src/training/train_classifier.py), [`src/evaluation/evaluate_5fold_cv.py`](src/evaluation/evaluate_5fold_cv.py)
   Computes the 8 actionability features, builds context strings (`[{app_name}] Mandate: {checkable_test} | Policy: {clause_text}`), and runs stratified 5-fold CV across all **826 clauses** with leak-free inner-CV threshold calibration.
8. **Runtime Gate Training** — [`src/inference/train_gate.py`](src/inference/train_gate.py) (and legacy [`src/inference/calibrate_gate.py`](src/inference/calibrate_gate.py))
   Trains Gate v2 (`models/predict_gate_v2.joblib`) on the **771** `qwen3:8b`-labelled platform clauses to predict whether an unseen clause addresses any statutory rule.
9. **Report Card Generation** — [`src/evaluation/generate_report_card.py`](src/evaluation/generate_report_card.py)
   Computes platform rankings, act-by-act matrices, and category gap tables across all **826 clauses** in [`reports/`](reports/).
10. **API & Dashboard Serving** — [`src/api/server.py`](src/api/server.py), [`src/inference/predictor.py`](src/inference/predictor.py), [`frontend/`](frontend/)
    Serves audit reports and real-time clause compliance predictions over FastAPI on port `8000` and renders the React UI via Vite.

---

## Repository Structure

```text
MajorProject/
├── corpus/
│   ├── dpdp_taxonomy_final.json          # 38 statutory rules across 3 Acts & 11 categories
│   └── labeled_clauses_bootstrap.csv     # 826 labelled clauses (771 qwen3:8b + 55 manual)
├── docs/
│   └── architecture/                     # Exported SVG/PNG architecture diagrams
├── frontend/                             # React 19 + Vite 8 + Tailwind CSS v4 dashboard
├── models/
│   ├── context_classifier.joblib         # MiniLM + 8-feature LR classifier (tau_c=0.55, tau_p=0.40)
│   ├── predict_gate_v2.joblib            # Gate v2 LR relevance gate (trained on 771 qwen3:8b clauses)
│   ├── predict_gate.json                 # Legacy cosine gate configuration
│   └── baseline/                         # Baseline evaluation artifacts (eval_test.json, etc.)
├── reports/
│   ├── audit_report_summary.json         # Aggregated corpus & platform audit summary (826 clauses)
│   ├── category_gap_analysis.csv         # Category-level coverage & quality gaps
│   ├── cross_validation_report.json      # Leak-free 5-fold stratified CV report (0.7712 Macro-F1)
│   ├── platform_act_compliance_matrix.csv# Platform scores by Act
│   └── platform_overall_rankings.csv     # Overall platform scorecard rankings
├── src/
│   ├── api/                              # FastAPI server (server.py)
│   ├── evaluation/                       # 5-fold CV, confusion matrix, and report card scripts
│   ├── extraction/                       # Government Act & social media policy extractors
│   ├── filtering/                        # Recall-first filtering & boilerplate removal
│   ├── inference/                        # Predictor, Gate v2 training, and cosine gate calibration
│   ├── labeling/                         # Ollama qwen3:8b clause annotation
│   ├── taxonomy/                         # Taxonomy generation, triage, and consolidation
│   └── training/                         # Feature extraction, classifier training, and dataset splits
└── tests/
    └── test_predict.py                   # FastAPI /api/predict & /api/health integration tests
```

---

## Setup

### 1. Python Environment

Python **3.9+** is recommended (verified on `Python 3.12.6`). Install Python dependencies from [`requirements.txt`](requirements.txt):

```powershell
pip install -r requirements.txt
```

Core dependencies in `requirements.txt`: `pymupdf`, `python-docx`, `pandas`, `fastapi>=0.104.1`, `uvicorn[standard]>=0.24.0`, `pydantic>=2.0.0`, `joblib>=1.3.0`, `scikit-learn>=1.3.0`, `transformers>=4.30.0`, `torch>=2.0.0`, `ollama>=0.1.0`, `sentence-transformers>=2.2.0`.

*(Optional for scanned PDFs: `pillow`, `pytesseract`, and `tesseract-ocr`.)*

### 2. Local LLM (Ollama)

For taxonomy generation and clause labelling stages, install [Ollama](https://ollama.com/) and pull `qwen3:8b`:

```powershell
ollama pull qwen3:8b
```

### 3. Frontend

Install Node.js dependencies in [`frontend/`](frontend/):

```powershell
cd frontend
npm install
```

---

## Running

### Offline Pipeline Commands

Run all Python commands from the repository root:

```powershell
# 1. Extract & filter government acts
python src/extraction/extract_government_clauses.py --ocr
python src/filtering/filter_government_clauses.py

# 2. Extract & filter platform policies
python src/extraction/extract_social_media_clauses.py --ocr
python src/filtering/filter_social_media_clauses.py

# 3. Label policy clauses (requires Ollama running qwen3:8b)
python src/labeling/label_policy_clauses.py

# 4. Run 5-fold stratified cross-validation & generate scorecards (826 clauses)
python src/evaluation/evaluate_5fold_cv.py
python src/evaluation/generate_report_card.py

# 5. Train Gate v2 for /api/predict (trained on the 771 qwen3:8b-labelled clauses)
python -m src.inference.train_gate
```

### Starting the API Backend

```powershell
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
```

*(Alternatively: `python -m src.api.server`.)*

### Starting the Frontend Dashboard

```powershell
cd frontend
npm run dev
```

### Running Tests

```powershell
python -m pytest tests/test_predict.py -v
```

---

## API Reference

All endpoints are served by [`src/api/server.py`](src/api/server.py) on port `8000`.

| Method | Path | Purpose | Example Response Fields |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/rankings` | Returns normalized platform compliance scores | `platform`, `DPDP Act 2023`, `DPDP Rules 2025`, `IT Act 2000`, `final`, `combined_final_pct` |
| `GET` | `/api/statutory-matrix` | Returns the act-by-act statutory compliance matrix | `Platform`, `dpdp_act`, `dpdp_rules`, `it_act`, `final_pct`, `Combined Final %` |
| `GET` | `/api/metrics` | Returns classifier evaluation metrics (`models/baseline/eval_test.json`) | `primary_model` (`name`, `architecture`, `accuracy`, `macro_f1`, `per_class_f1`), `baseline` |
| `POST` | `/api/predict` | Evaluates a policy clause (`clause_text`, optional `app_name`) | `verdict`, `probabilities`, `thresholds` (`compliant`, `partial`), `matched_rule`, `gate`, `model` |
| `GET` | `/api/health` | Reports background model-loading status | `status` (`loading` \| `ready` \| `error`), `detail` |

---

## Results

- **Corpus Composition (826 Total Clauses):**
  [`corpus/labeled_clauses_bootstrap.csv`](corpus/labeled_clauses_bootstrap.csv) combines **771 clauses** generated via `qwen3:8b` (`586` *Not Addressed*, `134` *Partially Compliant*, `51` *Compliant*) with **55 manually annotated clauses** (`9` *Partially Compliant*, `46` *Compliant*), totaling **826 clauses** (`586` *Not Addressed*, `143` *Partially Compliant*, `97` *Compliant*).
- **Three-Class Compliance Classifier (Leak-Free 5-Fold Cross-Validation on All 826 Clauses):**
  Evaluated in [`reports/cross_validation_report.json`](reports/cross_validation_report.json) using per-fold `RobustScaler` and inner 3-fold threshold calibration ($\tau_{\text{Compliant}} = 0.55$, $\tau_{\text{Partial}} = 0.40$):
  - **Mean Macro-F1:** `0.7712` (`± 0.0398`)
  - **Mean Accuracy:** `88.26%`
  - **Per-Class F1:** *Not Addressed* `0.9614` (`P: 0.9672, R: 0.9556`) | *Partially Compliant* `0.7405` (`P: 0.6763, R: 0.8182`) | *Compliant* `0.6082` (`P: 0.7027, R: 0.5361`)
  *(Note: An earlier figure of `0.8035` Macro-F1 in `models/baseline/eval_test.json` was affected by a label/threshold calibration leak; see the `diagnostics-ablation` branch for the full leakage audit.)*
- **Gate v2 (Stratified 5-Fold Cross-Validation on the 771 `qwen3:8b`-Labelled Clauses):**
  Trained on the **771** `qwen3:8b`-labelled platform clauses (`185` addressing a statutory rule), Gate v2 ([`models/predict_gate_v2.joblib`](models/predict_gate_v2.joblib)) achieves:
  - **Balanced Accuracy:** `0.7873` (`± 0.0563`)
  - **ROC-AUC:** `0.8678` (`± 0.0258`)
  - **Precision / Recall:** `0.5391` (`± 0.0754`) / `0.7946` (`± 0.1034`)
  *(Compared against the cosine gate baseline on the same 771-clause folds: Balanced Accuracy `0.6272 ± 0.0254`, ROC-AUC `0.6455 ± 0.0322`.)*

---

## Limitations

- **Policy text only:** Audits are based strictly on public policy documents, not technical or operational implementation.
- **Gate dependency on unseen text:** Predictions for new clauses via `/api/predict` depend on Gate v2 (`models/predict_gate_v2.joblib`) to determine whether a clause addresses a statutory rule and to select the candidate mandate.
- **Hybrid annotation provenance:** 771 clauses were generated via `qwen3:8b` and supplemented by 55 manually annotated clauses (`INGESTED*`) to expand coverage of under-represented compliance mandates.
- **Minority-class scarcity:** Even after adding the 55 manually annotated clauses, the `Compliant` class remains smaller (**97** of **826** clauses) than `Not Addressed` (**586**).

---

## License & Contributors

- **License:** TODO
- **Contributors:** TODO