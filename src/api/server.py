"""
src/api/server.py
FastAPI backend with normalized keys and automated final % computation
to ensure frontend tables and gauges render non-zero values.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="DPDP Statutory Compliance API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models" / "baseline"

class ClauseRequest(BaseModel):
    clause_text: str

def clean_matrix_records(df: pd.DataFrame) -> list[dict]:
    """
    Normalizes statutory matrix records and ensures all possible 
    'final' column aliases exist with valid numeric float percentages.
    """
    # If the first column is unnamed or named Platform, ensure clean naming
    cols = list(df.columns)
    if cols and cols[0] != "Platform" and cols[0] != "platform":
        df = df.rename(columns={cols[0]: "Platform"})
        
    records = []
    for _, row in df.iterrows():
        rec = row.to_dict()
        
        # Extract platform name
        platform = str(rec.get("Platform") or rec.get("platform") or rec.get("app_name") or "")
        
        # Safely parse act scores
        def parse_score(val):
            if val is None or val == "":
                return 0.0
            try:
                return float(str(val).replace("%", "").strip())
            except ValueError:
                return 0.0

        dpdp_act = parse_score(rec.get("DPDP Act 2023") or rec.get("dpdp_act"))
        dpdp_rules = parse_score(rec.get("DPDP Rules 2025") or rec.get("dpdp_rules"))
        it_act = parse_score(rec.get("IT Act 2000") or rec.get("it_act"))
        
        # Calculate macro-average if missing or zero
        existing_final = (
            rec.get("Combined Final %") or 
            rec.get("Combined Final") or 
            rec.get("combined_final_pct") or 
            rec.get("final") or 
            rec.get("final_pct") or 
            rec.get("combined_statutory_pct") or 
            rec.get("effective_compliance_pct")
        )
        
        final_val = parse_score(existing_final)
        if final_val == 0.0:
            final_val = round(float(np.mean([dpdp_act, dpdp_rules, it_act])), 1)

        # Populate ALL common key aliases so the frontend can never read undefined/0
        augmented_rec = {
            "platform": platform,
            "Platform": platform,
            "app_name": platform,
            "DPDP Act 2023": dpdp_act,
            "DPDP Rules 2025": dpdp_rules,
            "IT Act 2000": it_act,
            "dpdp_act": dpdp_act,
            "dpdp_rules": dpdp_rules,
            "it_act": it_act,
            "final": final_val,
            "final_pct": final_val,
            "final_score": final_val,
            "Combined Final": final_val,
            "Combined Final %": final_val,
            "combined_final_pct": final_val,
            "combined_statutory_pct": final_val,
            "effective_compliance_pct": final_val,
        }
        records.append(augmented_rec)
        
    return records

@app.get("/api/rankings")
def get_rankings():
    # Try loading overall rankings first
    rankings_file = REPORTS_DIR / "platform_overall_rankings.csv"
    matrix_file = REPORTS_DIR / "platform_act_compliance_matrix.csv"
    
    # If the frontend is hitting /api/rankings for this specific card, return the normalized records
    if matrix_file.exists():
        df_mat = pd.read_csv(matrix_file)
        return clean_matrix_records(df_mat)
        
    if rankings_file.exists():
        df = pd.read_csv(rankings_file)
        return df.fillna("").to_dict(orient="records")

    raise HTTPException(status_code=404, detail="No ranking or matrix reports found.")

@app.get("/api/statutory-matrix")
def get_matrix():
    matrix_file = REPORTS_DIR / "platform_act_compliance_matrix.csv"
    if not matrix_file.exists():
        raise HTTPException(status_code=404, detail="Statutory matrix report not found.")
    df = pd.read_csv(matrix_file)
    return clean_matrix_records(df)

def per_class_f1(classification_report):
    """Per-class F1 from a sklearn classification_report text block."""
    scores = {}
    for line in classification_report.splitlines():
        for cls in ("Not Addressed", "Partially Compliant", "Compliant"):
            if line.strip().startswith(cls + " "):
                scores[cls] = float(line.split()[-2])
    return scores

@app.get("/api/metrics")
def get_metrics():
    # models/baseline/eval_test.json: 5-fold CV results (keys are mean_macro_f1 / mean_accuracy)
    baseline_eval_path = MODELS_DIR / "eval_test.json"
    if not baseline_eval_path.exists():
        raise HTTPException(status_code=404, detail=f"{baseline_eval_path} not found.")
    with open(baseline_eval_path, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    metrics = {
        "accuracy": baseline["mean_accuracy"],
        "macro_f1": baseline["mean_macro_f1"],
        "macro_f1_std": baseline.get("std_macro_f1"),
        "per_class_f1": per_class_f1(baseline.get("classification_report", "")),
        "evaluation": baseline.get("evaluation_method"),
        "n_clauses": baseline.get("total_clauses_evaluated"),
    }
    return {
        "primary_model": {
            "name": "MiniLM-L6-v2 + 8 Actionability Features",
            "architecture": baseline.get("architecture"),
            **metrics,
        },
        "baseline": {**metrics, "status": "Active Production"},
    }

PREDICT_MODEL_PATH = MODELS_DIR / "predict_model.joblib"
_predictor = {}  # loaded once: {"model": ClauseModel, "embedder": SentenceTransformer}


def load_predictor():
    """Load the clause model (src/training/train_predict_model.py) and its encoder once."""
    if not _predictor:
        if not PREDICT_MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"{PREDICT_MODEL_PATH} not found; run: python -m src.training.train_predict_model")
        from sentence_transformers import SentenceTransformer
        bundle = joblib.load(PREDICT_MODEL_PATH)
        _predictor["model"] = bundle["model"]
        _predictor["embedder"] = SentenceTransformer(bundle["encoder"])
    return _predictor


@app.post("/api/predict")
def predict_clause(req: ClauseRequest):
    from src.training.clause_model import CLASSES, encode_clauses, extract_advanced_actionability

    clause = req.clause_text.strip()
    if not clause:
        raise HTTPException(status_code=422, detail="clause_text is empty.")
    predictor = load_predictor()
    model = predictor["model"]
    try:
        probs = model.predict_proba(encode_clauses(predictor["embedder"], [clause]),
                                    extract_advanced_actionability([clause]))[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    prob_by_class = {str(cls): float(p) for cls, p in zip(model.classes_, probs)}
    verdict = max(prob_by_class, key=prob_by_class.get)  # most probable class
    return {
        "verdict": verdict,
        "confidence": round(prob_by_class[verdict], 4),  # probability of the predicted verdict
        "probabilities": {cls: round(prob_by_class[cls], 4) for cls in CLASSES},
        "model": "all-MiniLM-L6-v2 + 8 actionability features (clause text only)",
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=True)