"""
Calibrate the /api/predict rule gate once -> models/predict_gate.json.

For every clause in corpus/labeled_clauses_bootstrap.csv:
  score  = max MiniLM cosine(clause, checkable_test) over select_candidate_rules(clause)   (RuleGate.best)
  target = best_match_taxonomy_id != NONE
The threshold is the score value that maximises the gate's balanced accuracy (ties -> lower threshold).

This only configures the endpoint's mandate choice. It does not touch the model, its thresholds, or any
reported metric. It is fitted on the same corpus the deployed model was trained on, so the numbers are
in-sample.

Run: python -m src.inference.calibrate_gate
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.predictor import GATE_PATH, MODEL_PATH, RuleGate, encode, load_taxonomy  # noqa: E402

CORPUS = ROOT / "corpus" / "labeled_clauses_bootstrap.csv"


def gate_metrics(score: np.ndarray, target: np.ndarray, t: float) -> dict:
    passed = score >= t
    tp, fp = int((passed & target).sum()), int((passed & ~target).sum())
    fn, tn = int((~passed & target).sum()), int((~passed & ~target).sum())
    recall, specificity = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {"threshold": float(t), "balanced_accuracy": (recall + specificity) / 2,
            "precision": tp / max(tp + fp, 1), "recall": recall, "specificity": specificity,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    import joblib
    from sentence_transformers import SentenceTransformer
    name = joblib.load(MODEL_PATH)["embedder_model_name"]
    embedder = SentenceTransformer(name)
    gate = RuleGate(embedder, load_taxonomy())
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    vecs = encode(embedder, df["clause_text"].tolist())
    scores = np.array([gate.best(t, v)[1] for t, v in zip(df["clause_text"], vecs)])
    target = (df["best_match_taxonomy_id"].str.strip() != "NONE").to_numpy()

    grid = np.unique(scores)
    rows = [gate_metrics(scores, target, t) for t in grid]
    best = max(rows, key=lambda r: (round(r["balanced_accuracy"], 12), -r["threshold"]))
    out = {**{k: best[k] for k in ("threshold", "balanced_accuracy", "precision", "recall")},
           "specificity": best["specificity"], "confusion": {k: best[k] for k in ("tp", "fp", "fn", "tn")},
           "n_clauses": int(len(df)), "n_with_rule": int(target.sum()),
           "score": "max cosine(clause, checkable_test) over select_candidate_rules candidates",
           "embedder": name, "calibrated_on": str(CORPUS.relative_to(ROOT)).replace("\\", "/"),
           "criterion": "max balanced accuracy of (score >= threshold) vs best_match_taxonomy_id != NONE",
           "note": "in-sample (same corpus as the deployed model); configures /api/predict only",
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    GATE_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"score quartiles with rule: {np.percentile(scores[target], [25, 50, 75]).round(3).tolist()}; "
          f"without: {np.percentile(scores[~target], [25, 50, 75]).round(3).tolist()}")
    print(f"wrote {GATE_PATH}")


if __name__ == "__main__":
    main()
