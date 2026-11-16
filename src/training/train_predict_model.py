"""
src/training/train_predict_model.py
Train the model served by /api/predict (src/training/clause_model.py) on all clauses
and save it to models/baseline/predict_model.joblib.

Before the final fit it runs the same stratified 5-fold split as
evaluate_5fold_cv_enhanced.py (shuffle, random_state=42) with every fold fit on its
training rows only and argmax decisions, and writes the result to
models/baseline/predict_model_eval.json.

Run from the repo root: python -m src.training.train_predict_model
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from src.training.clause_model import CLASSES, ENCODER_NAME, ClauseModel, encode_clauses, extract_advanced_actionability

CORPUS_PATH = Path("corpus/labeled_clauses_bootstrap.csv")
MODEL_PATH = Path("models/baseline/predict_model.joblib")
EVAL_PATH = Path("models/baseline/predict_model_eval.json")


def main():
    df = pd.read_csv(CORPUS_PATH)
    texts, y = df["clause_text"].astype(str).values, df["verdict"].values
    print(f"[INFO] {len(df)} clauses: {df['verdict'].value_counts().to_dict()}")

    embedder = SentenceTransformer(ENCODER_NAME)
    embeddings = encode_clauses(embedder, texts)
    actionability = extract_advanced_actionability(texts)

    # 5-fold CV, same split as evaluate_5fold_cv_enhanced.py
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_f1s, fold_accs, all_true, all_pred = [], [], [], []
    for fold, (tr, te) in enumerate(skf.split(embeddings, y), 1):
        model = ClauseModel().fit(embeddings[tr], actionability[tr], y[tr])
        pred = model.predict(embeddings[te], actionability[te])
        fold_f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))
        fold_accs.append(accuracy_score(y[te], pred))
        all_true.extend(y[te])
        all_pred.extend(pred)
        print(f"Fold {fold}/5 | Macro-F1: {fold_f1s[-1]:.4f} | Accuracy: {fold_accs[-1] * 100:.2f}%")

    report = classification_report(all_true, all_pred, labels=list(CLASSES), digits=4, zero_division=0)
    print(f"\nMean Macro-F1: {np.mean(fold_f1s):.4f} (+/- {np.std(fold_f1s):.4f}) | Mean Accuracy: {np.mean(fold_accs) * 100:.2f}%")
    print(report)

    # Final model on all clauses
    model = ClauseModel().fit(embeddings, actionability, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "encoder": ENCODER_NAME, "trained_at": datetime.now().isoformat(),
                 "n_clauses": int(len(df))}, MODEL_PATH)

    EVAL_PATH.write_text(json.dumps({
        "model": "all-MiniLM-L6-v2 (clause text) + 8 actionability features, LogisticRegression C=0.5 balanced, argmax",
        "input": "clause_text only (no LLM-chosen rule)",
        "evaluation_method": "Stratified 5-Fold CV (shuffle, random_state=42), fit on training folds only",
        "total_clauses_evaluated": int(len(df)),
        "mean_macro_f1": round(float(np.mean(fold_f1s)), 4),
        "std_macro_f1": round(float(np.std(fold_f1s)), 4),
        "mean_accuracy": round(float(np.mean(fold_accs)), 4),
        "fold_macro_f1s": [round(float(f), 4) for f in fold_f1s],
        "confusion_matrix": {"labels": list(CLASSES),
                             "counts": confusion_matrix(all_true, all_pred, labels=list(CLASSES)).tolist()},
        "classification_report": report,
    }, indent=2))
    print(f"[SUCCESS] Saved {MODEL_PATH} and {EVAL_PATH}")


if __name__ == "__main__":
    main()
