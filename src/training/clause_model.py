"""
src/training/clause_model.py
Clause-text classifier served by /api/predict: all-MiniLM-L6-v2 embedding of the
clause text + the 8 actionability features of evaluate_5fold_cv_enhanced.py,
LogisticRegression (C=0.5, balanced). Shared by training (train_predict_model.py)
and the API so both build features the same way.

Input is the clause text only. The 0.8035 evaluation pipeline embedded the
LLM-chosen rule with each clause, which is not available for a new clause, so
the served model is trained on the same input the API receives.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ENCODER_NAME = "all-MiniLM-L6-v2"
ACTIONABILITY_WEIGHT = 0.50  # as in evaluate_5fold_cv_enhanced.py
CLASSES = ("Not Addressed", "Partially Compliant", "Compliant")

# Keyword lists and features from archive_stale_scripts/evaluate_5fold_cv_enhanced.py
HEDGING_TERMS = ["may", "where feasible", "endeavor", "reasonable efforts", "strive", "when appropriate", "from time to time", "to the extent", "as applicable", "could", "might"]
ACTION_TERMS = ["settings", "click", "delete your account", "will delete", "end-to-end encrypt", "transparency report", "do not share", "never sell", "must obtain", "you can request", "you can access", "download your data", "port your data", "opt-out", "unsubscribe", "disable", "turn off", "manage", "control"]
REQUIREMENT_KEYWORDS = ["requirement", "requirement:", "must", "shall", "required", "needs to", "has to", "is mandatory", "subject to"]
COMMITMENT_KEYWORDS = ["commit", "committed", "commitment", "committed to", "dedicated", "ensure", "guarantee", "will"]
MECHANISM_KEYWORDS = ["mechanism", "process", "procedure", "steps", "how to", "instructions", "click", "link", "button", "navigate", "access", "go to"]


def extract_advanced_actionability(texts):
    """Extract 8 actionability features per clause."""
    features = []
    for t in texts:
        t = str(t)
        tl = t.lower()

        hedge_count = sum(1 for w in HEDGING_TERMS if w in tl)
        action_count = sum(1 for w in ACTION_TERMS if w in tl)
        has_nav = int(">" in t or "->" in t or "http" in t or "@" in t or "click" in tl)
        length = len(t.split())

        req_count = sum(1 for w in REQUIREMENT_KEYWORDS if w in tl)
        commit_count = sum(1 for w in COMMITMENT_KEYWORDS if w in tl)
        mechanism_count = sum(1 for w in MECHANISM_KEYWORDS if w in tl)

        total_action_signals = action_count + mechanism_count + commit_count
        actionability_ratio = total_action_signals / max(1, hedge_count + total_action_signals)

        features.append([
            hedge_count,
            action_count,
            has_nav,
            length / 100.0,
            req_count,
            commit_count,
            mechanism_count,
            actionability_ratio
        ])
    return np.array(features, dtype=np.float32)


def encode_clauses(embedder, texts):
    """L2-normalised MiniLM embeddings of the clause texts."""
    return embedder.encode([str(t).strip() for t in texts], show_progress_bar=False, normalize_embeddings=True)


class ClauseModel:
    """StandardScaler (actionability, fit on training rows) + LogisticRegression on [embedding | 0.5 * scaled features]."""

    def __init__(self, C=0.5):
        self.C = C

    def _combine(self, embeddings, actionability):
        return np.hstack([embeddings, self.scaler_.transform(actionability) * ACTIONABILITY_WEIGHT])

    def fit(self, embeddings, actionability, y):
        self.scaler_ = StandardScaler().fit(actionability)
        self.classifier_ = LogisticRegression(C=self.C, max_iter=1000, class_weight="balanced", random_state=42)
        self.classifier_.fit(self._combine(embeddings, actionability), y)
        self.classes_ = self.classifier_.classes_
        return self

    def predict_proba(self, embeddings, actionability):
        return self.classifier_.predict_proba(self._combine(embeddings, actionability))

    def predict(self, embeddings, actionability):
        return self.classes_[np.argmax(self.predict_proba(embeddings, actionability), axis=1)]
