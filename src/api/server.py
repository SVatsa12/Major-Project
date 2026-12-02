"""
src/api/server.py
FastAPI backend with normalized keys and automated final % computation
to ensure frontend tables and gauges render non-zero values.
"""
from contextlib import asynccontextmanager
from pathlib import Path
import json
import logging
import threading
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.inference import predictor as predictor_mod

log = logging.getLogger(__name__)

# /api/predict model files; module-level so tests can point them elsewhere before startup
PREDICT_MODEL_PATH = predictor_mod.MODEL_PATH
PREDICT_GATE_PATH = predictor_mod.GATE_V2_PATH   # gate v2 is the default
_predictor = None            # Predictor, loaded once per process start
_predictor_error = None      # reason it could not be loaded
_predictor_status = "loading"   # "loading" | "ready" | "error"


def _load_predictor(model_path, gate_path):
    global _predictor, _predictor_error, _predictor_status
    try:
        p = predictor_mod.Predictor(model_path, gate_path)
        _predictor, _predictor_status = p, "ready"
    except Exception as exc:  # the other endpoints keep working; /api/predict answers 503
        _predictor_error, _predictor_status = str(exc), "error"
        log.error("predict model not loaded: %s", exc)


@asynccontextmanager
async def lifespan(_app):
    """Start loading the model in the background so the API (and /api/health) answer immediately."""
    global _predictor, _predictor_error, _predictor_status
    _predictor, _predictor_error, _predictor_status = None, None, "loading"
    threading.Thread(target=_load_predictor, args=(PREDICT_MODEL_PATH, PREDICT_GATE_PATH),
                     name="load-predictor", daemon=True).start()
    yield
    _predictor = None


app = FastAPI(title="DPDP Statutory Compliance API", version="1.0.0", lifespan=lifespan)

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
    clause_text: str = Field(..., min_length=20, max_length=5000)
    app_name: str = "Platform"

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
    cv_report_path = REPORTS_DIR / "cross_validation_report.json"
    baseline_eval_path = MODELS_DIR / "eval_test.json"
    eval_path = cv_report_path if cv_report_path.exists() else baseline_eval_path
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail=f"{eval_path} not found.")
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    report_dict = eval_data.get("classification_report_dict")
    if isinstance(report_dict, dict):
        class_f1 = {
            cls: round(float(report_dict[cls]["f1-score"]), 4)
            for cls in ("Not Addressed", "Partially Compliant", "Compliant")
            if cls in report_dict and "f1-score" in report_dict[cls]
        }
    else:
        class_f1 = per_class_f1(eval_data.get("classification_report", ""))

    metrics = {
        "accuracy": eval_data["mean_accuracy"],
        "macro_f1": eval_data["mean_macro_f1"],
        "macro_f1_std": eval_data.get("std_macro_f1"),
        "per_class_f1": class_f1,
        "evaluation": eval_data.get("evaluation_method"),
        "n_clauses": eval_data.get("total_clauses_evaluated"),
    }
    architecture = eval_data.get("architecture") or (
        "all-MiniLM-L6-v2 (384-dim) + 8 Actionability Features + LogisticRegression"
    )
    return {
        "primary_model": {
            "name": "MiniLM-L6-v2 + 8 Actionability Features",
            "architecture": architecture,
            **metrics,
        },
        "baseline": {**metrics, "status": "Active Production"},
    }

@app.get("/api/health")
def health():
    detail = {"loading": "Loading the prediction model…",
              "ready": f"{predictor_mod.MODEL_LABEL}; gate {_predictor.gate_type if _predictor else ''}".strip(),
              "error": f"Prediction model unavailable: {_predictor_error}"}[_predictor_status]
    return {"status": _predictor_status, "detail": detail}


@app.post("/api/predict")
def predict_clause(req: ClauseRequest):
    if _predictor_status == "loading":
        raise HTTPException(status_code=503, detail="Prediction model is still loading; try again shortly.")
    if _predictor is None:
        raise HTTPException(status_code=503,
                            detail=f"Prediction model unavailable: {_predictor_error or 'not loaded'}")
    try:
        return _predictor.predict(req.clause_text, (req.app_name or "Platform").strip() or "Platform")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=True)