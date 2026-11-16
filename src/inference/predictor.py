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

Mandate choice. Training used each clause's labelled rule as the mandate and "General Policy" for every
Not Addressed clause. A new clause has no label, so a gate decides whether it addresses any rule
(no LLM call):

  gate "v2" (default; models/predict_gate_v2.joblib, src/inference/train_gate.py)
      LogisticRegression on [MiniLM(clause) | 8 actionability features | per-category keyword hits]
      -> P(has rule); passed if P >= the CV-chosen threshold.
  gate "cosine" (previous gate; models/predict_gate.json, src/inference/calibrate_gate.py)
      max MiniLM cosine(clause, checkable_test) over select_candidate_rules candidates >= threshold.

  If the gate passes, the mandate is the select_candidate_rules candidate with the highest cosine to its
  checkable_test (v2: if there is no candidate, the best of all 38 rules by that cosine). Otherwise
  the mandate is "General Policy", as in training for NONE.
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
GATE_V2_PATH = ROOT / "models" / "predict_gate_v2.joblib"
GATE_PATH = ROOT / "models" / "predict_gate.json"            # cosine gate (kept, not default)
TAXONOMY_PATH = ROOT / "corpus" / "dpdp_taxonomy_final.json"
MODEL_LABEL = "context_classifier (MiniLM + 8 actionability features + LR)"
REQUIRED_KEYS = ("classifier", "scaler", "embedder_model_name", "feature_names", "context_format",
                 "threshold_compliant", "threshold_partial", "classes")
GATE_V2_KEYS = ("model", "scaler", "threshold", "feature_spec")
KEYWORD_CATEGORIES = sorted(lpc.CATEGORY_KEYWORD_MAP)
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
    return embedder.encode(list(texts), show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)


# ---------------------------------------------------------------------------------------------------
# Gate v2 features (shared by src/inference/train_gate.py and serving)
# ---------------------------------------------------------------------------------------------------

def keyword_hits(texts) -> np.ndarray:
    """Per-category count of CATEGORY_KEYWORD_MAP keywords occurring (substring) in the lowercased text."""
    out = np.zeros((len(texts), len(KEYWORD_CATEGORIES)), dtype=float)
    for i, t in enumerate(texts):
        low = str(t).lower()
        for j, cat in enumerate(KEYWORD_CATEGORIES):
            out[i, j] = sum(kw in low for kw in lpc.CATEGORY_KEYWORD_MAP[cat])
    return out


def gate_v2_features(embedder, texts) -> tuple[np.ndarray, np.ndarray]:
    """(clause embedding [n, 384], handcrafted [n, 8 actionability + 10 keyword-category counts])."""
    texts = [str(t) for t in texts]
    hand = np.hstack([extract_actionability_features(np.array(texts, dtype=object)), keyword_hits(texts)])
    return encode(embedder, texts), hand


def gate_v2_matrix(emb: np.ndarray, hand: np.ndarray, scaler) -> np.ndarray:
    return np.hstack([emb, scaler.transform(hand)])


def feature_spec(embedder_name: str) -> dict:
    return {"embedding": f"{embedder_name} on the clause text alone, normalize_embeddings=True",
            "handcrafted": ["actionability:" + n for n in
                            ("hedge_density", "action_verb_count", "has_ui_path", "has_contact_mechanism",
                             "has_timeline_sla", "commitment_ratio", "clause_length_norm",
                             "parental_verification_marker")]
                           + ["keyword_hits:" + c for c in KEYWORD_CATEGORIES],
            "keyword_hits": "count of label_policy_clauses.CATEGORY_KEYWORD_MAP keywords found as substrings "
                            "of the lowercased clause",
            "scaler": "StandardScaler on the handcrafted columns only; embedding unscaled",
            "layout": "[embedding | scaled handcrafted]"}


@dataclass
class GateResult:
    type: str                     # "v2" or "cosine"
    probability: float            # v2: P(has rule); cosine: best cosine score
    threshold: float
    passed: bool
    rule: dict[str, Any] | None   # mandate rule when passed, else None

    @property
    def taxonomy_id(self) -> str:
        return self.rule["taxonomy_id"] if (self.passed and self.rule) else NO_RULE

    def as_dict(self) -> dict:
        return {"type": self.type, "probability": self.probability, "threshold": self.threshold,
                "passed": self.passed}


class RuleGate:
    """Rule choice by cosine; also the previous ("cosine") gate when a threshold is given."""

    def __init__(self, embedder, taxonomy: list[dict[str, Any]], threshold: float | None = None):
        self.embedder, self.taxonomy, self.threshold = embedder, taxonomy, threshold
        # select_candidate_rules' semantic fallback needs its module-level embedder and taxonomy cache;
        # share this process's MiniLM instance (same model name) instead of loading a second copy.
        if lpc._taxonomy_embedder is None:
            lpc._taxonomy_embedder = embedder
        lpc._embed_taxonomy(taxonomy)
        self.ids = [r["taxonomy_id"] for r in taxonomy]
        self.test_mat = encode(embedder, [r["checkable_test"] for r in taxonomy])
        self.test_vecs = dict(zip(self.ids, self.test_mat))

    def best(self, clause_text: str, clause_vec: np.ndarray | None = None) -> tuple[dict | None, float]:
        """Best select_candidate_rules candidate by cosine to its checkable_test; (None, -1.0) if none."""
        cands = lpc.select_candidate_rules(clause_text, self.taxonomy)
        if not cands:
            return None, -1.0
        if clause_vec is None:
            clause_vec = encode(self.embedder, [clause_text])[0]
        sims = [float(np.dot(clause_vec, self.test_vecs[c["taxonomy_id"]])) for c in cands]
        i = int(np.argmax(sims))  # first candidate wins ties (candidates are already ranked)
        return cands[i], sims[i]

    def best_overall(self, clause_vec: np.ndarray) -> dict:
        return self.taxonomy[int(np.argmax(self.test_mat @ clause_vec))]

    def __call__(self, clause_text: str) -> GateResult:
        if self.threshold is None:
            raise PredictorUnavailable("cosine gate threshold not set")
        rule, score = self.best(clause_text)
        passed = rule is not None and score >= self.threshold
        return GateResult("cosine", score, self.threshold, passed, rule if passed else None)


class GateV2:
    """P(clause addresses some rule) from models/predict_gate_v2.joblib; rule chosen by RuleGate."""

    def __init__(self, embedder, art: dict, rules: RuleGate):
        self.embedder, self.model, self.scaler = embedder, art["model"], art["scaler"]
        self.threshold, self.rules = float(art["threshold"]), rules
        n_hand = len(art["feature_spec"]["handcrafted"])
        if n_hand != 8 + len(KEYWORD_CATEGORIES):
            raise PredictorUnavailable(f"gate v2 expects {n_hand} handcrafted features; code builds "
                                       f"{8 + len(KEYWORD_CATEGORIES)} (keyword map changed?)")
        self.pos = list(self.model.classes_).index(True)

    def __call__(self, clause_text: str) -> GateResult:
        emb, hand = gate_v2_features(self.embedder, [clause_text])
        p = float(self.model.predict_proba(gate_v2_matrix(emb, hand, self.scaler))[0, self.pos])
        passed = p >= self.threshold
        rule = None
        if passed:
            rule, _ = self.rules.best(clause_text, emb[0])
            if rule is None:
                rule = self.rules.best_overall(emb[0])
        return GateResult("v2", p, self.threshold, passed, rule)


class Predictor:
    """Loaded once (FastAPI lifespan); predict() is then cheap."""

    def __init__(self, model_path: Path = MODEL_PATH, gate_path: Path | None = None,
                 taxonomy_path: Path = TAXONOMY_PATH, gate_type: str = "v2"):
        if gate_type not in ("v2", "cosine"):
            raise ValueError(f"gate_type must be 'v2' or 'cosine', got {gate_type!r}")
        gate_path = Path(gate_path or (GATE_V2_PATH if gate_type == "v2" else GATE_PATH))
        if not Path(model_path).exists():
            raise PredictorUnavailable(f"model file not found: {model_path}")
        if not gate_path.exists():
            script = "train_gate" if gate_type == "v2" else "calibrate_gate"
            raise PredictorUnavailable(f"gate file not found: {gate_path} (run python -m src.inference.{script})")
        try:
            art = joblib.load(model_path)
        except Exception as exc:
            raise PredictorUnavailable(f"could not load {model_path}: {exc}") from exc
        missing = [k for k in REQUIRED_KEYS if k not in art]
        if missing:
            raise PredictorUnavailable(f"{Path(model_path).name} lacks keys {missing}")
        try:
            if gate_type == "v2":
                gate_art = joblib.load(gate_path)
                miss = [k for k in GATE_V2_KEYS if k not in gate_art]
                if miss:
                    raise PredictorUnavailable(f"{gate_path.name} lacks keys {miss}")
            else:
                gate_art = json.loads(gate_path.read_text(encoding="utf-8"))
                float(gate_art["threshold"])
        except PredictorUnavailable:
            raise
        except Exception as exc:
            raise PredictorUnavailable(f"could not read gate file {gate_path}: {exc}") from exc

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
        if gate_type == "v2":
            self.gate = GateV2(self.embedder, gate_art, RuleGate(self.embedder, self.taxonomy))
        else:
            self.gate = RuleGate(self.embedder, self.taxonomy, float(gate_art["threshold"]))
        self.gate_type = gate_type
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
        rule = self.tax_map[g.taxonomy_id] if g.taxonomy_id != NO_RULE else None
        return {
            "verdict": self.decide(probs),
            "probabilities": {c: float(probs[self.classes.index(c)])
                              for c in ("Compliant", "Partially Compliant", "Not Addressed")},
            "thresholds": {"compliant": self.threshold_compliant, "partial": self.threshold_partial},
            "matched_rule": None if rule is None else {k: rule[k] for k in ("taxonomy_id", "act", "category",
                                                                             "requirement")},
            "gate": g.as_dict(),
            "model": MODEL_LABEL,
        }
