"""
src/inference/predictor.py
Inference for POST /api/predict with the deployed context classifier (models/context_classifier.joblib).

The model input is built exactly as train_final_model.py builds it:
  context  = build_context_texts(df, tax_map)            (src/training/train_classifier.py)
  emb      = SentenceTransformer(embedder_model_name).encode(context, convert_to_numpy=True,
                                                         normalize_embeddings=True)
  feats    = scaler.transform(extract_actionability_features(clause_text))   (8 features)
  X        = np.hstack([emb, feats])
and the verdict uses the training decision rule:
  Compliant if p_compliant >= threshold_compliant, elif p_partial >= threshold_partial -> Partially
  Compliant, else Not Addressed.

Rule gate. Training used each clause's labelled rule as the mandate and "General Policy" for every
Not Addressed clause. A new clause has no label, so the mandate is chosen without an LLM:
  1. candidates = select_candidate_rules(clause, taxonomy)   (deterministic keyword + semantic routing,
                                                               src/labeling/label_policy_clauses.py)
  2. score = max MiniLM cosine(clause, candidate.checkable_test)
  3. score >= GATE threshold (models/predict_gate.json, from src/inference/calibrate_gate.py)
       -> that candidate is the mandate; otherwise "General Policy" (as in training for NONE).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.labeling import label_policy_clauses as lpc  # noqa: E402
from src.training.feature_extraction import extract_actionability_features  # noqa: E402
from src.training.train_classifier import build_context_texts  # noqa: E402

MODEL_PATH = ROOT / "models" / "context_classifier.joblib"
GATE_PATH = ROOT / "models" / "predict_gate.json"
TAXONOMY_PATH = ROOT / "corpus" / "dpdp_taxonomy_final.json"
MODEL_LABEL = "context_classifier (MiniLM + 8 actionability features + LR)"
REQUIRED_KEYS = ("classifier", "scaler", "embedder_model_name", "feature_names", "context_format",
                 "threshold_compliant", "threshold_partial", "classes")
NO_RULE = "NONE"


class PredictorUnavailable(RuntimeError):
    """Model, gate file or taxonomy missing or unreadable."""


def load_taxonomy(path: Path = TAXONOMY_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        raise PredictorUnavailable(f"taxonomy not found: {path}")
    taxonomy = json.loads(path.read_text(encoding="utf-8"))
    if len(taxonomy) != 38:
        raise PredictorUnavailable(f"expected 38 taxonomy rules in {path.name}, found {len(taxonomy)}")
    return taxonomy


def encode(embedder, texts: list[str]) -> np.ndarray:
    """Same call as train_final_model.py (default batch size, normalised, numpy)."""
    return embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)


@dataclass
class GateResult:
    rule: dict[str, Any] | None   # best candidate (whether or not it passed)
    score: float                  # best cosine, -1.0 if there were no candidates
    passed: bool

    @property
    def taxonomy_id(self) -> str:
        return self.rule["taxonomy_id"] if (self.passed and self.rule) else NO_RULE


class RuleGate:
    """Picks the mandate rule for an unlabelled clause (no LLM)."""

    def __init__(self, embedder, taxonomy: list[dict[str, Any]], threshold: float | None = None):
        self.embedder, self.taxonomy, self.threshold = embedder, taxonomy, threshold
        # select_candidate_rules' semantic fallback needs its module-level embedder and taxonomy cache;
        # share this process's MiniLM instance (same model name) instead of loading a second copy.
        if lpc._taxonomy_embedder is None:
            lpc._taxonomy_embedder = embedder
        lpc._embed_taxonomy(taxonomy)
        ids = [r["taxonomy_id"] for r in taxonomy]
        self.test_vecs = dict(zip(ids, encode(embedder, [r["checkable_test"] for r in taxonomy])))

    def best(self, clause_text: str, clause_vec: np.ndarray | None = None) -> tuple[dict | None, float]:
        cands = lpc.select_candidate_rules(clause_text, self.taxonomy)
        if not cands:
            return None, -1.0
        if clause_vec is None:
            clause_vec = encode(self.embedder, [clause_text])[0]
        sims = [float(np.dot(clause_vec, self.test_vecs[c["taxonomy_id"]])) for c in cands]
        i = int(np.argmax(sims))  # first candidate wins ties (candidates are already ranked)
        return cands[i], sims[i]

    def __call__(self, clause_text: str) -> GateResult:
        if self.threshold is None:
            raise PredictorUnavailable("gate threshold not set")
        rule, score = self.best(clause_text)
        return GateResult(rule, score, rule is not None and score >= self.threshold)


class Predictor:
    """Loaded once (FastAPI lifespan); predict() is then cheap."""

    def __init__(self, model_path: Path = MODEL_PATH, gate_path: Path = GATE_PATH,
                 taxonomy_path: Path = TAXONOMY_PATH):
        if not Path(model_path).exists():
            raise PredictorUnavailable(f"model file not found: {model_path}")
        if not Path(gate_path).exists():
            raise PredictorUnavailable(f"gate file not found: {gate_path} "
                                       "(run python -m src.inference.calibrate_gate)")
        try:
            art = joblib.load(model_path)
        except Exception as exc:
            raise PredictorUnavailable(f"could not load {model_path}: {exc}") from exc
        missing = [k for k in REQUIRED_KEYS if k not in art]
        if missing:
            raise PredictorUnavailable(f"{Path(model_path).name} lacks keys {missing}")
        try:
            gate = json.loads(Path(gate_path).read_text(encoding="utf-8"))
            self.gate_threshold = float(gate["threshold"])
        except Exception as exc:
            raise PredictorUnavailable(f"could not read gate threshold from {gate_path}: {exc}") from exc

        self.clf, self.scaler = art["classifier"], art["scaler"]
        self.threshold_compliant = float(art["threshold_compliant"])
        self.threshold_partial = float(art["threshold_partial"])
        self.classes = list(self.clf.classes_)
        if sorted(self.classes) != sorted(["Compliant", "Partially Compliant", "Not Addressed"]):
            raise PredictorUnavailable(f"unexpected classes {self.classes}")
        try:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(art["embedder_model_name"])
        except Exception as exc:
            raise PredictorUnavailable(f"could not load embedder {art['embedder_model_name']}: {exc}") from exc
        self.taxonomy = load_taxonomy(taxonomy_path)
        self.tax_map = {r["taxonomy_id"]: r for r in self.taxonomy}
        self.gate = RuleGate(self.embedder, self.taxonomy, self.gate_threshold)
        n_in = self.clf.coef_.shape[1]
        dim_fn = (getattr(self.embedder, "get_embedding_dimension", None)
                  or self.embedder.get_sentence_embedding_dimension)
        if n_in != dim_fn() + len(art["feature_names"]):
            raise PredictorUnavailable(f"classifier expects {n_in} inputs; embedder + features do not match")

    # -- input vector: identical to train_final_model.py ------------------------------------------
    def build_inputs(self, df: pd.DataFrame) -> np.ndarray:
        """df columns: app_name, clause_text, best_match_taxonomy_id (rule id or NONE)."""
        contexts = build_context_texts(df, self.tax_map)
        emb = encode(self.embedder, contexts)
        feats = self.scaler.transform(extract_actionability_features(df["clause_text"].values))
        return np.hstack([emb, feats])

    def decide(self, probs: np.ndarray) -> str:
        p_c = probs[self.classes.index("Compliant")]
        p_p = probs[self.classes.index("Partially Compliant")]
        if p_c >= self.threshold_compliant:
            return "Compliant"
        if p_p >= self.threshold_partial:
            return "Partially Compliant"
        return "Not Addressed"

    def predict(self, clause_text: str, app_name: str = "Platform") -> dict[str, Any]:
        g = self.gate(clause_text)
        df = pd.DataFrame([{"app_name": app_name, "clause_text": clause_text,
                            "best_match_taxonomy_id": g.taxonomy_id}])
        probs = self.clf.predict_proba(self.build_inputs(df))[0]
        rule = self.tax_map[g.taxonomy_id] if g.passed else None
        return {
            "verdict": self.decide(probs),
            "probabilities": {c: float(probs[self.classes.index(c)])
                              for c in ("Compliant", "Partially Compliant", "Not Addressed")},
            "thresholds": {"compliant": self.threshold_compliant, "partial": self.threshold_partial},
            "matched_rule": None if rule is None else {k: rule[k] for k in ("taxonomy_id", "act", "category",
                                                                             "requirement")},
            "gate": {"score": g.score, "threshold": self.gate_threshold, "passed": g.passed},
            "model": MODEL_LABEL,
        }
