# India Data Governance & Compliance Audit Engine: End-to-End Technical Report

**Project Title:** Multi-Act Statutory Compliance Audit & NLP Classification Framework

**Jurisdictional Scope:**
- Digital Personal Data Protection Act, 2023 (DPDP Act 2023)
- DPDP Rules 2025
- Information Technology Act, 2000 & Intermediary Guidelines (IT Act 2000)

**Target Entities Audited:** WhatsApp, Meta, Telegram, Snapchat, Google, YouTube

**Annotated Corpus by Platform (`corpus/labeled_clauses_bootstrap.csv` — 826 Total Clauses):**

> **Corpus Provenance:** `corpus/labeled_clauses_bootstrap.csv` comprises **826 total clauses**:
> - **771** extracted platform policy clauses bootstrapped via local Ollama (`qwen3:8b`): `586` *Not Addressed*, `134` *Partially Compliant*, `51` *Compliant*.
> - **55** manually annotated supplemental clauses (`label_status` starting with `INGESTED*`: `9` *Partially Compliant*, `46` *Compliant*) added to address minority-class scarcity.
> - **Combined Total (826 clauses):** `586` *Not Addressed* (70.9%), `143` *Partially Compliant* (17.3%), `97` *Compliant* (11.7%) — **240 positive governance clauses**.
>
> The **main 3-class classifier** (`models/context_classifier.joblib`, `reports/cross_validation_report.json`) and **all platform/statutory report cards** (`reports/*.csv`, `reports/*.json`) are evaluated on **all 826 clauses**, whereas **Gate v2** (`models/predict_gate_v2.joblib`, `src/inference/train_gate.py`) is trained exclusively on the **771** `qwen3:8b`-labelled natural policy clauses (`185` positive vs. `586` negative) so natural clause base rates are preserved.

| Platform | Total Clauses | Governance (Positive) Clauses |
|---|---:|---:|
| WhatsApp | 268 | 78 |
| Meta | 149 | 39 |
| Telegram | 131 | 29 |
| Snapchat | 112 | 28 |
| Google | 106 | 44 |
| YouTube | 60 | 22 |
| **Total** | **826** | **240** |

**Underlying Architecture:** Legal NLP · Local LLM Inference (`qwen3:8b`) · Vector Embeddings (`all-MiniLM-L6-v2`) · Actionability Feature Engineering · Logistic Regression + Gate v2 · FastAPI + React Dashboard

---

## 1. Executive Architecture & Pipeline Workflow

The repository implements a closed-loop regulatory engineering pipeline from raw statutory PDFs/DOCX documents to an interactive web audit dashboard and live prediction API:

1. **Extraction** — Ingests 8 raw statutory PDF/DOCX files and social-media privacy terms across 6 platforms, parsing them into structured clauses.
2. **Filtering** — Applies non-destructive, recall-first regex and domain heuristics to identify candidate clauses for compliance auditing.
3. **Taxonomy Engineering** — Dynamically generates a normalized statutory taxonomy across Indian data protection statutes via LLM extraction (`qwen3:8b`), semantic similarity clustering (deduplication at `0.85`), and legal consolidation (`38` canonical rules across `3` Acts and `11` categories).
4. **LLM-Guided Labeling** — Annotates the 771 extracted social media policy clauses against the statutory taxonomy using candidate gating, keyword routing, and `all-MiniLM-L6-v2` semantic embedding fallbacks, then merges 55 manually annotated `INGESTED*` supplemental clauses to form the 826-clause corpus.
5. **Classifier & Gate Training** — Trains the 392-dimensional Context-Conditioned Hybrid Classifier (`all-MiniLM-L6-v2` + 8 actionability features + `RobustScaler` + balanced multinomial `LogisticRegression`) evaluated via leak-free 5-fold stratified CV on all 826 clauses, and trains **Gate v2** exclusively on the 771 natural policy clauses.
6. **Regulatory Compliance Auditing** — Computes multi-act statutory coverage, clause quality scores, domain gap analysis, and platform rankings across all 826 clauses.
7. **Full-Stack Serving & Dashboard** — Serves audit reports and real-time clause predictions (`POST /api/predict`) via a FastAPI backend (`src/api/server.py`, port `8000`) and a React 19 + Vite 8 + Tailwind CSS 4 dashboard (`frontend/`).

```
[Raw Legal Acts (8 files) & Platform Policies (6 platforms)]
         |
         v
[1. Extraction Engine] ──────────> government_clauses.csv / social_media_clauses.csv
         |
         v
[2. Filtering & Triage] ────────> government_clauses_filtered.csv / social_media_clauses_for_labeling.csv
         |
         v
[3. Taxonomy Generation] ───────> dpdp_taxonomy_final.csv / dpdp_taxonomy_final.json (38 Rules, 3 Acts, 11 Categories)
         |
         v
[4. Bootstrap Labeling] ────────> labeled_clauses_bootstrap.csv (771 qwen3:8b + 55 INGESTED* = 826 clauses)
         |
         +────────────────────────────────────────+
         v                                        v
[5a. Hybrid Classifier & 5-Fold CV (826)]  [5b. Gate v2 Training (771 natural clauses)]
  -> models/context_classifier.joblib        -> models/predict_gate_v2.joblib
  -> reports/cross_validation_report.json         |
         |                                        |
         +──────────────────+─────────────────────+
                            v
[6. Evaluation & Audit] ────────> platform_overall_rankings.csv / platform_act_compliance_matrix.csv
                            |
                            v
[7. FastAPI (port 8000) & React Dashboard (frontend/)]
```

---

## 2. Stage 1: Document Ingestion & Clause Extraction

### 2.1 Government Acts Extraction

**Executable Script:** `src/extraction/extract_government_clauses.py`

**Source Inputs:** `datasets/GovernmentActs/` (8 statutory documents: `DPDP_2023.pdf`, `DPDP_2025.pdf`, `it_act_2000_updated.pdf`, `AirportAuthority.pdf`, `RTI-Act_English.pdf`, `The_Disaster_Management_Act_2005.PDF`, `The_Patents_Act_1970.PDF`, `The_TRAI_Act_1997_New.docx`)

**Engineering Logic:**
- Uses `pymupdf` (with `fitz` fallback) for PDFs and `python-docx` for DOCX files to extract page-by-page text, with optional OCR fallback via `pytesseract` (`--ocr`) for scanned or low-density pages.
- Employs conservative header/footer regex stripping to remove repeated gazette running headers, page numbers, and court stamps.
- Splits statutory text into atomic legal provisions using hierarchical delimiters: Sections, Subsections, Clauses, Sub-clauses, Explanations, and Provisos.

**Output Artifacts Generated:**

| File | Format | Description |
|---|---|---|
| `datasets/GovernmentActs/government_clauses.csv` | CSV | Primary tabular corpus of raw extracted statutory clauses |
| `datasets/GovernmentActs/government_clauses.json` | JSON | Structured records including page provenance, line offsets, and chapter metadata |
| `datasets/GovernmentActs/government_clause_duplicate_report.json` | JSON | Deduplication log tracking identical legal subsections |

---

### 2.2 Social Media Policies Extraction

**Executable Script:** `src/extraction/extract_social_media_clauses.py`

**Source Inputs:** `datasets/SocialMediaPolicies/` across 6 platform directories (`Google`, `Meta`, `Snapchat`, `Telegram`, `WhatsApp`, `Youtube`)

**Engineering Logic:**
- Recursively discovers PDF and optional DOCX policy files, extracting text page-by-page with optional OCR (`--ocr`).
- Splits documents by logical paragraphs, section headers, bullet lists, and sentence boundaries without arbitrary 300-character cuts.
- Assigns deterministic unique identifiers (`clause_id`) structured as `S{index:06d}` and preserves document, page, section, and hash metadata.

**Output Artifacts Generated:**

| File | Format | Description |
|---|---|---|
| `datasets/SocialMediaPolicies/social_media_clauses.csv` | CSV | Complete raw extracted policy clauses |
| `datasets/SocialMediaPolicies/social_media_clauses.json` | JSON | Structured document-level clause mapping |

---

## 3. Stage 2: Filtering, Normalization & Compliance Triage

### 3.1 Government Clauses Filtering

**Executable Script:** `src/filtering/filter_government_clauses.py`

**Output Artifacts Generated:**

| File | Format | Description |
|---|---|---|
| `datasets/GovernmentActs/government_clauses_filtered.csv` | CSV | Curated statutory clauses advancing to taxonomy synthesis |
| `datasets/GovernmentActs/government_clauses_cleaned.csv` | CSV | Normalized baseline legal text |
| `datasets/GovernmentActs/government_filter_summary.json` | JSON | Retention counts, regex hit statistics, and exclusion audit |

---

### 3.2 Social Media Pre-Filtering & Candidate Flagging

**Executable Script:** `src/filtering/filter_social_media_clauses.py`

**Output Artifacts Generated:**

| File | Format | Description |
|---|---|---|
| `datasets/SocialMediaPolicies/social_media_clauses_flagged.csv` | CSV | Full policy corpus enriched with category flag metadata |
| `datasets/SocialMediaPolicies/social_media_clauses_for_labeling.csv` | CSV | 771 curated candidate clauses for LLM labeling |

---

## 4. Stage 3: Multi-Act Taxonomy Synthesis & Consolidation

### 4.1 Candidate Extraction via Local LLM

**Executable Script:** `src/taxonomy/generate_taxonomy.py`

**Output Artifacts Generated:**

| File | Format | Description |
|---|---|---|
| `corpus/taxonomy_generation/taxonomy_candidates_raw.json` | JSON | Direct generative outputs from Ollama (`qwen3:8b`) batches |
| `corpus/taxonomy_generation/taxonomy_candidates_normalized.json` | JSON | Validated records matching the strict JSON schema |
| `corpus/taxonomy_generation/taxonomy_batch_manifest.json` | JSON | Checkpointed batch execution state |
| `corpus/taxonomy_generation/taxonomy_unmapped_clauses.json` | JSON | Unmapped administrative/procedural clauses |
| `corpus/taxonomy_generation/taxonomy_invalid_model_records.json` | JSON | Malformed JSON records rejected by schema validation |

### 4.2 Act-Level Triage

**Executable Script:** `src/taxonomy/triage_by_act.py`

**Output Artifacts Generated:**

| File | Format | Description |
|---|---|---|
| `corpus/taxonomy_generation/triage_by_act/ALL_TRIAGED_CANDIDATES.csv` | CSV | Unified triaged requirement catalog |
| `corpus/taxonomy_generation/triage_by_act/ALL_TRIAGED_CANDIDATES.json` | JSON | Full triaged structure with review flags |
| `corpus/taxonomy_generation/triage_by_act/ACT_TARGET_SUMMARY.json` | JSON | Candidate distribution per statutory act |

### 4.3 Final Taxonomy Consolidation

**Executable Script:** `src/taxonomy/consolidate_taxonomy.py`

**Logic:** Applies semantic deduplication (cosine similarity threshold = `0.85`), trims out-of-scope non-consumer mandates, enforces category diversity, and generates canonical taxonomy rules across **3 Acts** (`16` DPDP Act 2023, `15` DPDP Rules 2025, `7` IT Act 2000) and **11 categories**.

**Output Artifacts Generated:**

| File | Format | Description |
|---|---|---|
| `corpus/dpdp_taxonomy_final.csv` | CSV | Final 38-rule statutory compliance benchmark |
| `corpus/dpdp_taxonomy_final.json` | JSON | Authoritative taxonomy records with `checkable_test`, `required_concepts`, and `exclude_concepts` |
| `corpus/taxonomy_generation/final_consolidation_v2/CONSOLIDATION_SUMMARY.json` | JSON | Audit log of merged/pruned requirements |

---

## 5. Stage 4: Bootstrap Annotation & Dynamic Candidate Gating

### 5.1 Dynamic Gating & Labeling Engine

**Executable Script:** `src/labeling/label_policy_clauses.py`

**Model:** `qwen3:8b` (Temperature: `0.0`) · **Prompt Version:** `policy-labeling-v11-debiased-semantic`

**Algorithmic Flow (v11):**

1. **Category Keyword Matching** — Expanded platform-native keywords across 10 statutory categories (`CATEGORY_KEYWORD_MAP`, including `"law enforcement"`, `"legal process"`, `"servers located"`, `"security incident"`, and additional terms for IT Act and Cross-Border rules).
2. **Child-Safety Regulatory Context Gate** — Bare tokens (`child`, `minor`, `parent`) require compound statutory context terms (`consent`, `age limit`, `guardian`, `tracking`) to score category-keyword points.
3. **Per-Category Candidate Cap** — At most 2 rules from any single category can enter the 6-slot candidate set.
4. **Semantic Embedding Fallback** — If fewer than 3 candidates are found via keywords, pre-cached `all-MiniLM-L6-v2` embeddings (38 taxonomy vectors) compute cosine similarity to fill remaining slots.
5. **Strict JSON Classification** — Generates verdict, taxonomy rule match, verdict score, and legal justification enforced by JSON schema.

**Supplemental Minority-Class Ingestion (771 + 55 = 826 Clauses):**

After labeling the **771** extracted platform policy clauses (`586` Not Addressed, `134` Partially Compliant, `51` Compliant), **55** manually annotated supplemental clauses (`label_status` starting with `INGESTED*`: `9` Partially Compliant, `46` Compliant) were merged into `corpus/labeled_clauses_bootstrap.csv` to mitigate minority-class scarcity, yielding **826 total clauses** (`586` Not Addressed, `143` Partially Compliant, `97` Compliant).

**CLI Options:**

```bash
# Full corpus labeling
python -m src.labeling.label_policy_clauses --force-new-run

# Targeted platform re-labeling with merge-back
python -m src.labeling.label_policy_clauses --platform Meta,Youtube,Telegram --force-new-run
```

**Output Artifacts Generated:**

| File | Format | Description |
|---|---|---|
| `corpus/labeled_clauses_bootstrap.csv` | CSV | Master annotated dataset of 826 clauses (771 `qwen3:8b`-labelled + 55 `INGESTED*`) |
| `corpus/labeled_clauses_run_state.json` | JSON | Execution run metadata, prompt version, platform filter, and verdict distribution |
| `corpus/labeled_clauses_failures.json` | JSON | Parsing/execution error log |
| `corpus/label_cache/clause_*.json` | JSON | Per-clause cache keyed by SHA-256 of `(prompt_version, model, clause_text, candidates)` |

---

## 6. Stage 5: Active Learning, Gold Promotion & Auxiliary Splits

### 6.1 Candidate Promotion & Label Alignment

| File / Script | Format | Description |
|---|---|---|
| `corpus/candidates_for_compliance.csv` | CSV | Prioritized audit review queue for legal researchers |
| `corpus/labeled_clauses_gold.csv` | CSV | Validated benchmark containing audited gold labels |
| `src/training/align_ground_truth_labels.py` | Python | Aligns ground-truth labels across the 771 natural policy clauses |
| `src/training/recalibrate_corpus.py` | Python | Corpus recalibration utility |

### 6.2 Stratified Auxiliary Splits

**Executable Script:** `src/training/split_dataset.py`  
**Note:** Generates auxiliary stratified 70/15/15 train/val/test CSVs (`539` / `116` / `116` across 771 clauses) for standalone split experiments; the production classifier evaluation uses stratified 5-fold cross-validation over all 826 clauses (`src/evaluation/evaluate_5fold_cv.py`), while Gate v2 uses 5-fold stratified CV over the 771 natural clauses (`src/inference/train_gate.py`).

| File | Format | Description |
|---|---|---|
| `datasets/splits/train.csv` | CSV | Auxiliary stratified training split (539 rows) |
| `datasets/splits/val.csv` | CSV | Auxiliary stratified validation split (116 rows) |
| `datasets/splits/test.csv` | CSV | Auxiliary stratified test split (116 rows) |
| `corpus/labeled_clauses_final_train.csv` | CSV | Mirrored training dataset |
| `corpus/labeled_clauses_val.csv` | CSV | Mirrored validation dataset |

---

## 7. Stage 6: Production Hybrid Classifier & Runtime Gate v2

### 7.1 392-Dimensional Context-Conditioned Hybrid Classifier

**Executable Modules:** `src/training/train_classifier.py`, `src/training/feature_extraction.py`, `src/evaluation/evaluate_5fold_cv.py`  
**Deployed Artifact:** `models/context_classifier.joblib`  
*(Note: `src/inference/predictor.py` references `train_final_model.py` as the script that serialized `models/context_classifier.joblib`; on `main`, only its compiled bytecode `src/training/__pycache__/train_final_model.cpython-312.pyc` is present.)*

**Architecture & Feature Pipeline:**
- **Context Conditioning (`build_context_texts`):** Formats each input as:
  ```text
  [{app_name}] Mandate: {checkable_test} | Policy: {clause_text}
  ```
  where `checkable_test` is looked up from `corpus/dpdp_taxonomy_final.json` for matched clauses and set to `"General Policy"` when `best_match_taxonomy_id == "NONE"`.
- **Semantic Embeddings (384-d):** Encodes the context string with `SentenceTransformer("all-MiniLM-L6-v2")` using mean pooling and L2 normalization (`normalize_embeddings=True`).
- **Engineered Actionability Features (8-d, `src/training/feature_extraction.py`):**
  1. `hedge_density` — ratio of hedge words (`may`, `might`, `could`, `endeavor`, `attempt`, `where feasible`, `reasonable`, `appropriate`, `generally`, `typically`, `from time to time`) to word count
  2. `action_verb_count` — count of concrete action verbs (`delete`, `erase`, `notify`, `provide`, `restrict`, `rectify`, `withdraw`, `inform`, `escalate`, `terminate`, `purge`)
  3. `has_ui_path` — binary regex indicator for UI/settings navigation paths
  4. `has_contact_mechanism` — binary regex indicator for email/grievance/contact mechanisms
  5. `has_timeline_sla` — binary regex indicator for explicit time commitments/SLAs
  6. `commitment_ratio` — `C / (C + H + epsilon)` comparing commitment verbs (`will`, `shall`, `must`, `guarantee`, `ensure`) vs. hedge words
  7. `clause_length_norm` — `min(1.0, word_count / 100.0)`
  8. `parental_verification_marker` — binary regex indicator for child/parental consent verification markers
- **Scaling & Classification Head (392-d total):** Scales the 8 actionability features using per-fold `RobustScaler` (fit strictly on each training fold), concatenates `[384-d embedding | 8-d scaled features]`, and classifies with a class-balanced multinomial `LogisticRegression` (`C=1.0`, `penalty="l2"`, `solver="lbfgs"`, `max_iter=1000`, `class_weight="balanced"`).
- **Leak-Free Inner-CV Threshold Calibration:** Within each outer training fold, an inner 3-fold stratified CV grid-searches decision thresholds (`tau_compliant` in `[0.30, 0.70)`, `tau_partial` in `[0.20, 0.45)`) to maximize inner Macro-F1 subject to `Compliant` precision $\ge 0.70$. Median calibrated thresholds across the 5 outer folds are **`tau_compliant = 0.55`** and **`tau_partial = 0.40`** (stored in `models/context_classifier.joblib`).

### 7.2 Leak-Free 5-Fold Cross-Validation Results (`reports/cross_validation_report.json`)

Evaluated across **all 826 clauses** (`586` Not Addressed, `143` Partially Compliant, `97` Compliant) using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`:

| Metric | Value | Notes |
|---|---:|---|
| **Mean Macro-F1** | **0.7712** (± 0.0398) | Per-fold range: `0.7164` – `0.8300` |
| **Mean Accuracy** | **88.26%** | Per-fold range: `83.64%` – `91.52%` |
| **Not Addressed F1** | **0.9614** | Precision: `0.9672` · Recall: `0.9556` (support: `586`) |
| **Partially Compliant F1** | **0.7405** | Precision: `0.6763` · Recall: `0.8182` (support: `143`) |
| **Compliant F1** | **0.6082** | Precision: `0.7027` · Recall: `0.5361` (support: `97`) |

> **Leak-Free Integrity Note:** An earlier reported figure of **0.8035** Macro-F1 / **91.04%** Accuracy stored in `models/baseline/eval_test.json` suffered from threshold/split calibration leakage. The **0.7712** Macro-F1 / **88.26%** Accuracy in `reports/cross_validation_report.json` is the verified leak-free 5-fold CV benchmark.

### 7.3 Gate v2: Runtime Statutory Relevance Gate (`src/inference/train_gate.py`)

At inference time (`POST /api/predict`), an unseen clause has no ground-truth `best_match_taxonomy_id`. **Gate v2** (`models/predict_gate_v2.joblib`) predicts whether the clause addresses any statutory rule before selecting the best-matching rule from the 38-rule taxonomy:

- **Training Data (771 Natural Clauses):** Trained exclusively on the **771** `qwen3:8b`-labelled policy clauses (`185` with a rule vs. `586` with `NONE`), excluding the `55` `INGESTED*` rows so natural clause base rates are preserved.
- **Inputs & Model:** Concatenates `[384-d MiniLM clause embedding | StandardScaler(8 actionability features + 10 per-category keyword-hit counts)]` into a `LogisticRegression(class_weight="balanced", max_iter=5000)` classifier (`threshold = 0.3896`).
- **5-Fold Stratified CV Metrics (771 natural clauses):**
  - **Balanced Accuracy:** **0.7873** (± 0.0563) *(vs. `0.6272 ± 0.0254` for the legacy cosine gate in `models/predict_gate.json`)*
  - **ROC-AUC:** **0.8678** (± 0.0258) *(vs. `0.6455 ± 0.0322` for the cosine gate)*
  - **Precision:** **0.5391** (± 0.0754)
  - **Recall:** **0.7946** (± 0.1034)

---

## 8. Stage 7: Statutory Audit & Report Card Generation

### 8.1 Rigorous Scoring Methodology & Formulations

- **Executable Script:** `src/evaluation/generate_report_card.py`
- **Corpus Evaluated:** `corpus/labeled_clauses_bootstrap.csv` (**826 clauses** across 6 platforms: 771 `qwen3:8b`-labelled + 55 `INGESTED*`)
- **Taxonomy Denominators:** **38** total canonical rules (`16` DPDP Act 2023, `15` DPDP Rules 2025, `7` IT Act 2000), of which **28** are in active consumer-facing scope (`ACTIVE_RULES_COUNT = 28`).

#### Parameter Definitions & Valuation Rubric

* **$R_U$ (Unique Rules Matched)**: Count of distinct taxonomy rules addressed by a platform (`Compliant` or `Partially Compliant`).
* **$P$ (Positive Clauses)**: Subset of clauses receiving a substantive positive verdict (`Compliant` or `Partially Compliant`).
* **$V_i$ (Verdict Weight for Clause $i$)**:
  - `1.0` for **Compliant** (actionable, timeline-bound commitments).
  - `0.5` for **Partially Compliant** (vague or non-enforceable commitments).
  - `0.0` for **Not Addressed / Non-Compliant** (statutory gap or explicit rights waiver).

#### Mathematical Formulations (`src/evaluation/generate_report_card.py`)

```text
Strict Coverage %      = (R_U / 38) * 100
Applicable Scope %     = (R_U / 28) * 100
Clause Quality %       = (Sum(V_i for i in P) / |P|) * 100
Combined Statutory %   = (Total Platform Rule Points / 38) * 100
Effective Compliance % = (0.4 * Clause Quality %) + (0.6 * Combined Statutory %)
```

*(For `Combined Statutory %`, each unique rule earns `1.0` point if the platform has at least one `Compliant` clause for that rule, or `0.5` points if it only has `Partially Compliant` clauses.)*

#### Denominator Justification (38 Total vs. 28 Active Consumer-Facing Scope)

The canonical taxonomy contains **38 rules** (`16` DPDP Act 2023, `15` DPDP Rules 2025, `7` IT Act 2000). In `generate_report_card.py`, **28 rules** (`ACTIVE_RULES_COUNT = 28`) qualify for active consumer-facing scope: 3 internal Data Protection Board sanction/undertaking rules (`DPDP_ACT-0121`, `DPDP_ACT-0123`, `DPDP_ACT-0153`) are explicitly excluded via `GOVERNANCE_ONLY_IDS`, and rules without `High` consumer-facing assessability are filtered out of the `Applicable Scope %` denominator so platforms are not artificially penalized for omitting government-facing administrative provisions.

### 8.2 Verified Platform Scorecard Rankings (`reports/platform_overall_rankings.csv`)

| Platform | Audited Clauses | Governance Clauses | Rules Covered | Compliant | Partially Compliant | Clause Quality (%) | Strict Coverage (%) | Applicable Scope (%) | Combined Statutory (%) | Effective Compliance (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WhatsApp** | 268 | 78 | 24 | 31 | 47 | 69.9 | 63.2 | 85.7 | 48.7 | **57.2** |
| **Telegram** | 131 | 29 | 15 | 17 | 12 | 79.3 | 39.5 | 53.6 | 27.6 | **48.3** |
| **Google** | 106 | 44 | 20 | 14 | 30 | 65.9 | 52.6 | 71.4 | 32.9 | **46.1** |
| **Meta** | 149 | 39 | 19 | 21 | 18 | 76.9 | 50.0 | 67.9 | 25.0 | **45.8** |
| **Snapchat** | 112 | 28 | 16 | 9 | 19 | 66.1 | 42.1 | 57.1 | 27.6 | **43.0** |
| **YouTube** | 60 | 22 | 11 | 5 | 17 | 61.4 | 28.9 | 39.3 | 17.1 | **34.8** |

### 8.3 Act-by-Act Statutory Compliance Matrix (`reports/platform_act_compliance_matrix.csv`)

| Platform | DPDP Act 2023 (%) | DPDP Rules 2025 (%) | IT Act 2000 (%) | Combined Final (%) |
|---|---:|---:|---:|---:|
| **WhatsApp** | 50.0 | 53.3 | 35.7 | **48.7** |
| **Google** | 37.5 | 26.7 | 35.7 | **32.9** |
| **Snapchat** | 37.5 | 23.3 | 14.3 | **27.6** |
| **Telegram** | 37.5 | 23.3 | 14.3 | **27.6** |
| **Meta** | 31.2 | 20.0 | 21.4 | **25.0** |
| **YouTube** | 21.9 | 10.0 | 21.4 | **17.1** |

### 8.4 Generated Report Files

| File | Format | Description |
|---|---|---|
| `reports/platform_overall_rankings.csv` | CSV | Full platform rankings with all 10 scorecard metrics |
| `reports/platform_act_compliance_matrix.csv` | CSV | Act-by-act compliance + `combined_final_pct` |
| `reports/category_gap_analysis.csv` | CSV | Regulatory category coverage gaps |
| `reports/audit_report_summary.json` | JSON | Machine-readable audit summary |
| `reports/cross_validation_report.json` | JSON | Leak-free 5-fold CV metrics (`0.7712` Mean Macro-F1, `88.26%` Accuracy) |

---

## 9. Stage 8: Full-Stack FastAPI Backend & React Dashboard

### 9.1 FastAPI Inference & Reporting API (`src/api/server.py`, port `8000`)

The backend loads `models/context_classifier.joblib` and `models/predict_gate_v2.joblib` in a background lifespan thread (`src/inference/predictor.py`) so `/api/health` responds immediately while the SentenceTransformer embedder initializes.

| Method | Endpoint | Purpose | Key Response Fields |
|---|---|---|---|
| `GET` | `/api/health` | Reports background model-loading status | `status` (`loading` \| `ready` \| `error`), `detail` |
| `GET` | `/api/rankings` | Serves normalized platform compliance scores | `platform`, `DPDP Act 2023`, `DPDP Rules 2025`, `IT Act 2000`, `final`, `combined_final_pct` |
| `GET` | `/api/statutory-matrix` | Serves the act-by-act statutory matrix | `Platform`, `dpdp_act`, `dpdp_rules`, `it_act`, `final_pct`, `Combined Final %` |
| `GET` | `/api/metrics` | Serves model evaluation metrics (`models/baseline/eval_test.json`) | `primary_model` (`name`, `architecture`, `accuracy`, `macro_f1`, `per_class_f1`), `baseline` |
| `POST` | `/api/predict` | Evaluates an unseen policy clause (`clause_text`, `app_name`) | `verdict`, `probabilities`, `thresholds` (`compliant`, `partial`), `matched_rule`, `gate`, `model` |

### 9.2 React Dashboard (`frontend/`)

- **Stack:** React `19.2.8` · Vite `8.3.0` · Tailwind CSS `4.3.3` · `lucide-react`
- **Key Files:** `frontend/src/App.jsx`, `frontend/src/main.jsx`, `frontend/src/predictSamples.json`
- **Capabilities:** Visualizes platform compliance rankings, act-by-act statutory heatmaps/matrices, model metrics, and an interactive clause predictor backed by `POST /api/predict` (verified by `tests/test_predict.py`).

---

## 10. Complete Artifact Directory

| Step | File Path | Format | Description |
|---|---|---|---|
| 1. Extraction | `datasets/GovernmentActs/government_clauses.csv` | CSV | Raw statutory clauses |
| 1. Extraction | `datasets/GovernmentActs/government_clauses.json` | JSON | Clause records with page provenance |
| 1. Extraction | `datasets/GovernmentActs/government_clause_duplicate_report.json` | JSON | Duplicate detection report |
| 1. Extraction | `datasets/SocialMediaPolicies/social_media_clauses.csv` | CSV | Raw platform policy clauses |
| 1. Extraction | `datasets/SocialMediaPolicies/social_media_clauses.json` | JSON | Structured clause corpus |
| 2. Filtering | `datasets/GovernmentActs/government_clauses_filtered.csv` | CSV | Curated statutory clauses |
| 2. Filtering | `datasets/GovernmentActs/government_clauses_cleaned.csv` | CSV | Boilerplate-stripped legal text |
| 2. Filtering | `datasets/GovernmentActs/government_filter_summary.json` | JSON | Filter statistics |
| 2. Filtering | `datasets/SocialMediaPolicies/social_media_clauses_flagged.csv` | CSV | Category-enriched policy clauses |
| 2. Filtering | `datasets/SocialMediaPolicies/social_media_clauses_for_labeling.csv` | CSV | 771 LLM-labeling candidates |
| 3. Taxonomy | `corpus/taxonomy_generation/taxonomy_candidates_raw.json` | JSON | Raw `qwen3:8b` outputs |
| 3. Taxonomy | `corpus/taxonomy_generation/taxonomy_candidates_normalized.json` | JSON | Schema-validated requirements |
| 3. Taxonomy | `corpus/taxonomy_generation/taxonomy_batch_manifest.json` | JSON | Batch execution manifest |
| 3. Taxonomy | `corpus/taxonomy_generation/taxonomy_unmapped_clauses.json` | JSON | Unmapped administrative clauses |
| 3. Taxonomy | `corpus/taxonomy_generation/taxonomy_invalid_model_records.json` | JSON | Rejected model records |
| 3. Taxonomy | `corpus/taxonomy_generation/triage_by_act/ALL_TRIAGED_CANDIDATES.csv` | CSV | Triaged requirements catalog |
| 3. Taxonomy | `corpus/taxonomy_generation/triage_by_act/ALL_TRIAGED_CANDIDATES.json` | JSON | Structured triaged requirements |
| 3. Taxonomy | `corpus/taxonomy_generation/triage_by_act/ACT_TARGET_SUMMARY.json` | JSON | Per-act candidate distribution |
| 3. Taxonomy | `corpus/taxonomy_generation/final_consolidation_v2/FINAL_TAXONOMY_PROVISIONAL.csv` | CSV | Working taxonomy export |
| 3. Taxonomy | `corpus/taxonomy_generation/final_consolidation_v2/CONSOLIDATION_SUMMARY.json` | JSON | Merge/prune decision log |
| 3. Taxonomy | `corpus/dpdp_taxonomy_final.csv` | CSV | 38-rule compliance benchmark |
| 3. Taxonomy | `corpus/dpdp_taxonomy_final.json` | JSON | Taxonomy with `checkable_test` mandates |
| 4. Labeling | `corpus/labeled_clauses_bootstrap.csv` | CSV | 826 annotated clauses (771 `qwen3:8b` + 55 `INGESTED*`) |
| 4. Labeling | `corpus/labeled_clauses_run_state.json` | JSON | Labeling run metadata |
| 4. Labeling | `corpus/labeled_clauses_failures.json` | JSON | Inference error log |
| 4. Labeling | `corpus/label_cache/clause_*.json` | JSON | SHA-256 keyed per-clause cache |
| 5. Active Learning | `corpus/candidates_for_compliance.csv` | CSV | Human review queue |
| 5. Active Learning | `corpus/labeled_clauses_gold.csv` | CSV | Audited gold labels |
| 5. Partitioning | `datasets/splits/train.csv` | CSV | 539-row auxiliary training split |
| 5. Partitioning | `datasets/splits/val.csv` | CSV | 116-row auxiliary validation split |
| 5. Partitioning | `datasets/splits/test.csv` | CSV | 116-row auxiliary test split |
| 5. Partitioning | `corpus/labeled_clauses_final_train.csv` | CSV | Mirrored training set |
| 5. Partitioning | `corpus/labeled_clauses_val.csv` | CSV | Mirrored validation set |
| 6. Production Models | `models/context_classifier.joblib` | Joblib | Production 392-d MiniLM + 8-feature LR classifier + `RobustScaler` |
| 6. Production Models | `models/predict_gate_v2.joblib` | Joblib | Gate v2 LR relevance gate (trained on 771 natural clauses) |
| 6. Production Models | `models/predict_gate.json` | JSON | Legacy cosine gate configuration |
| 6. Production Models | `models/baseline/eval_test.json` | JSON | Legacy baseline metrics (`0.8035` Macro-F1, affected by threshold/split leakage) |
| 7. Reporting | `reports/cross_validation_report.json` | JSON | Leak-free 5-fold CV report (`0.7712` Macro-F1, `88.26%` Accuracy) |
| 7. Reporting | `reports/platform_overall_rankings.csv` | CSV | Platform rankings |
| 7. Reporting | `reports/platform_act_compliance_matrix.csv` | CSV | Act-by-act compliance matrix |
| 7. Reporting | `reports/category_gap_analysis.csv` | CSV | Regulatory gap analysis |
| 7. Reporting | `reports/audit_report_summary.json` | JSON | Machine-readable audit summary |
| 8. Architecture Docs | `docs/architecture/offline_pipeline.{svg,png}` | SVG/PNG | Exported offline pipeline diagram |
| 8. Architecture Docs | `docs/architecture/web_and_prediction.{svg,png}` | SVG/PNG | Exported API & web prediction diagram |

---

## 11. Execution Command Sequence (Full Replication)

```bash
# Step 1: Extraction
python -m src.extraction.extract_government_clauses
python -m src.extraction.extract_social_media_clauses

# Step 2: Filtering & Pre-labeling Triage
python -m src.filtering.filter_government_clauses
python -m src.filtering.filter_social_media_clauses

# Step 3: Taxonomy Candidate Synthesis & Consolidation
python -m src.taxonomy.generate_taxonomy
python -m src.taxonomy.triage_by_act
python -m src.taxonomy.consolidate_taxonomy

# Step 4: Bootstrap Labeling (Dynamic Gating & Embedding Fallback, requires Ollama qwen3:8b)
python -m src.labeling.label_policy_clauses --force-new-run

# Optional: Targeted platform re-labeling with merge-back
python -m src.labeling.label_policy_clauses --platform Meta,Youtube,Telegram --force-new-run

# Step 5: Auxiliary Dataset Partitioning & Label Alignment
python -m src.training.align_ground_truth_labels
python -m src.training.split_dataset

# Step 6: Leak-Free 5-Fold Cross-Validation & Gate v2 Training
python src/evaluation/evaluate_5fold_cv.py
python -m src.inference.train_gate

# Step 7: Multi-Act Compliance Report Card Generation
python src/evaluation/generate_report_card.py

# Step 8: Start API Backend, Frontend Dashboard & Integration Tests
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
cd frontend && npm run dev
python -m pytest tests/test_predict.py -v
```

---

## 12. Production Limitations & Scope Constraints

| Area | Limitation | Impact & Context |
|---|---|---|
| **Audit Scope** | Policy text only, not technical implementation | Evaluates public privacy policies and terms of service; does not verify backend engineering controls, encryption, or actual deletion workflows. |
| **Minority-Class Scarcity** | Only `97` `Compliant` clauses out of `826` (`51` in the `771` natural clauses + `46` `INGESTED*`) | Limits recall on the `Compliant` class (`0.5361` in 5-fold CV) despite `class_weight="balanced"` and threshold calibration. |
| **Inference Gate Dependency** | Unseen text prediction relies on Gate v2 (`models/predict_gate_v2.joblib`) | Because `/api/predict` receives unannotated text, `RuleGate` / `GateV2` must first decide whether a clause addresses a statutory rule (`ROC-AUC: 0.8678`, `Precision: 0.5391`, `Recall: 0.7946`) before selecting a mandate. |
| **Single-LLM Bootstrap Provenance** | All `771` natural policy clauses were initially bootstrapped with `qwen3:8b` | While `55` `INGESTED*` rows were manually annotated and gold/alignment checks exist, the bulk natural corpus reflects single-model `qwen3:8b` labeling (`policy-labeling-v11-debiased-semantic`). |
| **Metrics Endpoint Source** | `GET /api/metrics` reads `models/baseline/eval_test.json` (`0.8035`) | Retained in `src/api/server.py` for API compatibility; the authoritative leak-free 5-fold CV metrics (`0.7712` Macro-F1, `88.26%` Accuracy) are stored in `reports/cross_validation_report.json`. |

---

*Report updated on `main` | Verified against `corpus/`, `models/`, `reports/`, and `src/`*
