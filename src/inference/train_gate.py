"""
Gate v2 for /api/predict: does a clause address any taxonomy rule?  -> models/predict_gate_v2.joblib

Data    corpus/labeled_clauses_bootstrap.csv without the hand-written rows (label_status INGESTED*),
        771 real clauses. Target has_rule = best_match_taxonomy_id != "NONE".
Inputs  [MiniLM embedding of the clause alone | 8 actionability features | per-category keyword hits]
        (src/inference/predictor.gate_v2_features). StandardScaler on the handcrafted columns, fit inside
        each training fold.
Model   LogisticRegression(class_weight="balanced").
Eval    StratifiedKFold(5, shuffle=True, random_state=42). In each outer training fold the decision
        threshold maximises balanced accuracy on inner 5-fold out-of-fold probabilities; the model is then
        refit on the whole outer training fold and scored once on the outer test fold.
        The cosine gate (src/inference/calibrate_gate.py) is evaluated on the same rows and folds: its
        threshold is chosen on each outer training fold (it has no other parameters) and scored on the test fold.
Final   threshold from 5-fold out-of-fold probabilities on all rows; model refit on all rows.

This configures the endpoint only; the deployed classifier and all reported metrics are untouched.

Run: python -m src.inference.train_gate
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.predictor import (  # noqa: E402
    GATE_V2_PATH, MODEL_PATH, RuleGate, encode, feature_spec, gate_v2_features, gate_v2_matrix, load_taxonomy,
)

CORPUS = ROOT / "corpus" / "labeled_clauses_bootstrap.csv"
SEED, N_OUTER, N_INNER = 42, 5, 5


def make_lr():
    return LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED)


def fit(emb, hand, y):
    scaler = StandardScaler().fit(hand)
    return make_lr().fit(gate_v2_matrix(emb, hand, scaler), y), scaler


def proba(model, scaler, emb, hand):
    return model.predict_proba(gate_v2_matrix(emb, hand, scaler))[:, list(model.classes_).index(True)]


def best_threshold(score: np.ndarray, y: np.ndarray) -> float:
    """Score value maximising balanced accuracy of (score >= t); ties -> lowest t."""
    best_t, best_ba = None, -1.0
    for t in np.unique(score):
        ba = balanced_accuracy_score(y, score >= t)
        if ba > best_ba + 1e-12:
            best_t, best_ba = float(t), ba
    return best_t


def oof_proba(emb, hand, y, seed=SEED) -> np.ndarray:
    out = np.zeros(len(y))
    for tr, va in StratifiedKFold(N_INNER, shuffle=True, random_state=seed).split(hand, y):
        m, s = fit(emb[tr], hand[tr], y[tr])
        out[va] = proba(m, s, emb[va], hand[va])
    return out


def scores(y, score, t) -> dict:
    pred = score >= t
    return {"balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "roc_auc": roc_auc_score(y, score), "threshold": float(t)}


def summarize(rows: list[dict]) -> dict:
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows])),
                "folds": [float(r[k]) for r in rows]} for k in rows[0]}


def main():
    from sentence_transformers import SentenceTransformer
    emb_name = joblib.load(MODEL_PATH)["embedder_model_name"]
    embedder = SentenceTransformer(emb_name)
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    n_all = len(df)
    df = df[~df["label_status"].str.startswith("INGESTED")].reset_index(drop=True)
    y = (df["best_match_taxonomy_id"].str.strip() != "NONE").to_numpy()
    texts = df["clause_text"].tolist()
    print(f"[gate-v2] {len(df)} clauses (excluded {n_all - len(df)} INGESTED); has_rule = {int(y.sum())}")

    emb, hand = gate_v2_features(embedder, texts)
    rg = RuleGate(embedder, load_taxonomy())
    cos = np.array([rg.best(t, v)[1] for t, v in zip(texts, encode(embedder, texts))])

    v2_rows, cos_rows = [], []
    for k, (tr, te) in enumerate(StratifiedKFold(N_OUTER, shuffle=True, random_state=SEED).split(hand, y)):
        t = best_threshold(oof_proba(emb[tr], hand[tr], y[tr]), y[tr])
        m, s = fit(emb[tr], hand[tr], y[tr])
        v2_rows.append(scores(y[te], proba(m, s, emb[te], hand[te]), t))
        cos_rows.append(scores(y[te], cos[te], best_threshold(cos[tr], y[tr])))
        print(f"  fold {k}: v2 BA={v2_rows[-1]['balanced_accuracy']:.3f} AUC={v2_rows[-1]['roc_auc']:.3f} "
              f"(t={t:.3f}) | cosine BA={cos_rows[-1]['balanced_accuracy']:.3f} AUC={cos_rows[-1]['roc_auc']:.3f} "
              f"(t={cos_rows[-1]['threshold']:.3f})")
    cv = {"gate_v2": summarize(v2_rows), "cosine_gate": summarize(cos_rows)}

    final_t = best_threshold(oof_proba(emb, hand, y), y)
    model, scaler = fit(emb, hand, y)
    joblib.dump({
        "model": model, "scaler": scaler, "threshold": final_t, "feature_spec": feature_spec(emb_name),
        "cv_metrics": cv,
        "cv_protocol": "StratifiedKFold(5, shuffle=True, random_state=42); threshold by inner 5-fold OOF "
                       "balanced accuracy; cosine gate threshold chosen on each outer training fold",
        "data": {"corpus": "corpus/labeled_clauses_bootstrap.csv", "excluded": "label_status INGESTED*",
                 "n": int(len(df)), "n_has_rule": int(y.sum())},
        "target": 'best_match_taxonomy_id != "NONE"',
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, GATE_V2_PATH)

    def fmt(d, k):
        return f"{d[k]['mean']:.3f} ± {d[k]['std']:.3f}"
    print("\n| gate | balanced acc | precision | recall | ROC-AUC |\n|---|---|---|---|---|")
    for name, key in (("gate v2 (LR)", "gate_v2"), ("cosine gate", "cosine_gate")):
        print(f"| {name} | " + " | ".join(fmt(cv[key], k) for k in
                                         ("balanced_accuracy", "precision", "recall", "roc_auc")) + " |")
    print(f"\nfinal threshold {final_t:.4f}; wrote {GATE_V2_PATH}")


if __name__ == "__main__":
    main()
