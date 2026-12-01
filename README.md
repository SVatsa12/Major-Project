# Regulatory Policy Verification of Social Media Applications

An automated statutory compliance auditing system that evaluates public policy documents of consumer digital platforms operating in India against three governing legal frameworks: the **Digital Personal Data Protection Act, 2023 (DPDP Act 2023)**, the **Digital Personal Data Protection Rules, 2025 (DPDP Rules 2025)**, and the **Information Technology Act, 2000 & Intermediary Guidelines, 2021 (IT Act 2000)**.

---

## Overview & Key Results

* **Statutory Taxonomy:** 38 assessable rules derived from 9 surveyed Indian governance frameworks across **14 regulatory categories** (16 DPDP Act 2023, 15 DPDP Rules 2025, 7 IT Act 2000), of which **28 rules** are addressable in consumer-facing public documentation.
* **Annotated Corpus:** **826 expert-verified policy clauses** across **6 platform ecosystems** — **586 *Not Addressed* (70.9%)**, **143 *Partially Compliant* (17.3%)**, and **97 *Compliant* (11.7%)**.
* **Hybrid Context-Conditioned Classifier:** Concatenates L2-normalized 384-d `all-MiniLM-L6-v2` embeddings (encoded over `[app_name] Mandate: {statutory_test} | Policy: {clause_text}`) with **8 engineered actionability features** scaled via per-fold `RobustScaler` (392-d total), classified by a class-balanced, $L_2$-regularized multinomial `LogisticRegression` head ($C = 1.0$, `lbfgs`) with leak-free inner-CV calibrated thresholds ($\tau_{\text{Compliant}} = 0.55$, $\tau_{\text{Partial}} = 0.40$).
* **Cross-Validation Performance (Stratified 5-Fold CV, seed 42):**
  * **Mean Macro-F1:** **0.7712** ($\pm 0.0398$) — outperforming TF-IDF + LR (`0.6311`) and unconditioned MiniLM + MLP (`0.6403`) baselines
  * **Mean Accuracy:** **88.26%**
  * **Per-Class F1:** *Not Addressed* **0.9614** | *Partially Compliant* **0.7405** | *Compliant* **0.6082**

---

## Corpus & Platform Audit Scorecards

### Clause Corpus by Platform

| Platform | Total Clauses | Governance (Positive) Clauses |
| :--- | :---: | :---: |
| **WhatsApp** | 268 | 78 |
| **Meta** | 149 | 39 |
| **Telegram** | 131 | 29 |
| **Snapchat** | 112 | 28 |
| **Google** | 106 | 44 |
| **YouTube** | 60 | 22 |
| **Total** | **826** | **240** |

### Platform Audit Rankings (Verified Reference Corpus)

| Metric | WhatsApp | Google | Telegram | Snapchat | Meta | YouTube |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Final Clauses** | 268 | 106 | 131 | 112 | 149 | 60 |
| **Governance Clauses** | 78 | 44 | 29 | 28 | 39 | 22 |
| **Rules Covered** | 24 | 20 | 15 | 16 | 19 | 11 |
| **Compliant** | 31 | 14 | 17 | 9 | 21 | 5 |
| **Partially Compliant** | 47 | 30 | 12 | 19 | 18 | 17 |
| **Clause Quality — CQ (%)** | 69.9 | 65.9 | 79.3 | 66.1 | 76.9 | 61.4 |
| **Strict Coverage — SC (%)** | 63.2 | 52.6 | 39.5 | 42.1 | 50.0 | 28.9 |
| **Applicable Scope — AS (%)** | 85.7 | 71.4 | 53.6 | 57.1 | 67.9 | 39.3 |
| **Combined Statutory Score — CS (%)** | **48.7** | **32.9** | **27.6** | **27.6** | **25.0** | **17.1** |
| **Effective Compliance — EC (%)** | **57.2** | **46.1** | **48.3** | **43.0** | **45.8** | **34.8** |

### Act-by-Act Statutory Compliance Matrix (%)

| Platform | DPDP Act 2023 | DPDP Rules 2025 | IT Act 2000 | Combined (CS) |
| :--- | :---: | :---: | :---: | :---: |
| **WhatsApp** | 50.0 | 53.3 | 35.7 | **48.7** |
| **Google** | 37.5 | 26.7 | 35.7 | **32.9** |
| **Snapchat** | 37.5 | 23.3 | 14.3 | **27.6** |
| **Telegram** | 37.5 | 23.3 | 14.3 | **27.6** |
| **Meta** | 31.2 | 20.0 | 21.4 | **25.0** |
| **YouTube** | 21.9 | 10.0 | 21.4 | **17.1** |

### Regulatory Category Gap Analysis (14 Categories)

| Category | Clauses | Platforms Addressing | Avg. Quality (%) | Platforms Missing |
| :--- | :---: | :---: | :---: | :---: |
| Data Retention & Erasure | 46 | 6 / 6 | 69.6 | 0 |
| Security Safeguards | 44 | 6 / 6 | 69.3 | 0 |
| Data Principal Rights | 36 | 6 / 6 | 81.9 | 0 |
| Consent & Notice | 31 | 6 / 6 | 69.4 | 0 |
| Children / Vulnerable Groups | 27 | 5 / 6 | 63.0 | 1 |
| Intermediary / Platform Liability | 19 | 6 / 6 | 65.8 | 0 |
| Cross-Border Transfer | 11 | 5 / 6 | 54.5 | 1 |
| Grievance Redressal | 9 | 5 / 6 | 61.1 | 1 |
| Third-Party Data Sharing | 4 | 4 / 6 | 87.5 | 2 |
| Breach Notification | 4 | 3 / 6 | 100.0 | 3 |
| Automated Decision Making | 3 | 1 / 6 | 66.7 | 5 |
| Sensitive Data Handling | 2 | 1 / 6 | 75.0 | 5 |
| Significant Data Fiduciary Obligations | 2 | 1 / 6 | 50.0 | 5 |
| Transparency & Accountability | 2 | 2 / 6 | 100.0 | 4 |

---

## Scoring Framework

* **Strict Coverage ($\text{SC}$):** $(R_{\text{cov}} / 38) \times 100$ — breadth against all 38 rules in the statutory taxonomy.
* **Applicable Scope ($\text{AS}$):** $(R_{\text{cov}} / 28) \times 100$ — breadth against the 28 rules addressable in consumer-facing public documents.
* **Clause Quality ($\text{CQ}$):** $(\sum w_i / N_{\text{pos}}) \times 100$, where $w_i = 1.0$ for *Compliant* and $0.5$ for *Partially Compliant*.
* **Combined Statutory Score ($\text{CS}$):** $(\sum \text{Rule Scores} / 38) \times 100$, where each rule earns $1.0$ if at least one clause is *Compliant* and $0.5$ if only *Partially Compliant* clauses exist.
* **Effective Compliance ($\text{EC}$):** $0.4 \times \text{CQ} + 0.6 \times \text{CS}$.

---

## Repository Structure

```text
MajorProject/
├── corpus/
│   ├── dpdp_taxonomy_final.json          # 38 canonical statutory rules & checkable tests
│   └── labeled_clauses_bootstrap.csv     # 826 expert-verified policy clauses
├── datasets/                             # Raw & extracted statutory and platform policy files
├── models/
│   ├── context_classifier.joblib         # Trained 392-d MiniLM + 8-feature LR model & scaler
│   └── predict_gate_v2.joblib            # Runtime statutory relevance gate
├── reports/
│   ├── cross_validation_report.json      # 5-fold leak-free CV metrics (0.7712 Macro-F1)
│   ├── platform_overall_rankings.csv     # Platform scorecard rankings
│   ├── platform_act_compliance_matrix.csv# Act-by-act compliance matrix
│   └── category_gap_analysis.csv         # 14-category gap breakdown
├── src/
│   ├── extraction/                       # Government Act & social media policy clause extractors
│   ├── filtering/                        # Governance clause filtering
│   ├── taxonomy/                         # 38-rule taxonomy synthesis & deduplication
│   ├── labeling/                         # LLM bootstrap annotation (Ollama qwen3:8b)
│   ├── training/train_classifier.py      # Hybrid feature extraction & classifier training
│   ├── evaluation/evaluate_5fold_cv.py   # Stratified 5-fold CV with inner-fold calibration
│   ├── evaluation/generate_report_card.py# Platform & category scorecard generator
│   ├── inference/                        # Runtime rule-pairing (cosine >= 0.35) & prediction
│   └── api/                              # FastAPI backend serving /api/predict & audit reports
├── frontend/                             # React + Vite interactive compliance dashboard
└── tests/test_predict.py                 # End-to-end API prediction tests