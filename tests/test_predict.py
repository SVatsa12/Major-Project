"""
Tests for POST /api/predict (src/api/server.py + src/inference/predictor.py).

Run: python -m pytest tests/test_predict.py -v
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import server  # noqa: E402
from src.training.feature_extraction import extract_actionability_features  # noqa: E402
from src.training.train_classifier import build_context_texts  # noqa: E402

COMPLIANT = ("You can delete your account at any time from Settings > Account > Delete account. When you do, "
             "we permanently erase your personal data from our active systems within 30 days and from backups "
             "within 90 days, and we email you a confirmation once deletion is complete.")
PARTIAL = ("We may delete some of your information where feasible, and we may retain certain data for as long "
           "as we consider necessary for our business purposes.")
IRRELEVANT = ("You can change the font size, font family and colour theme of the app from the Display settings "
              "menu.")
LABELS = {"Compliant", "Partially Compliant", "Not Addressed"}


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as c:  # runs the lifespan: model loaded once
        assert server._predictor is not None, server._predictor_error
        yield c


def post(client, text, **kw):
    return client.post("/api/predict", json={"clause_text": text, **kw})


def check_shape(body):
    assert body["verdict"] in LABELS
    assert set(body["probabilities"]) == LABELS
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6
    assert set(body["thresholds"]) == {"compliant", "partial"}
    assert set(body["gate"]) == {"score", "threshold", "passed"}
    assert body["model"] == "context_classifier (MiniLM + 8 actionability features + LR)"
    if body["gate"]["passed"]:
        assert set(body["matched_rule"]) == {"taxonomy_id", "act", "category", "requirement"}
    else:
        assert body["matched_rule"] is None
    # verdict follows the training decision rule
    p, t = body["probabilities"], body["thresholds"]
    expected = ("Compliant" if p["Compliant"] >= t["compliant"]
                else "Partially Compliant" if p["Partially Compliant"] >= t["partial"] else "Not Addressed")
    assert body["verdict"] == expected


def test_compliant_clause(client):
    r = post(client, COMPLIANT, app_name="Platform")
    assert r.status_code == 200, r.text
    body = r.json()
    check_shape(body)
    print("\nCOMPLIANT:", json.dumps(body, indent=1))
    assert body["verdict"] == "Compliant"


def test_partial_clause(client):
    r = post(client, PARTIAL)
    assert r.status_code == 200, r.text
    body = r.json()
    check_shape(body)
    print("\nPARTIAL:", json.dumps(body, indent=1))
    assert body["verdict"] == "Partially Compliant"


def test_irrelevant_clause(client):
    r = post(client, IRRELEVANT)
    assert r.status_code == 200, r.text
    body = r.json()
    check_shape(body)
    print("\nIRRELEVANT:", json.dumps(body, indent=1))
    assert body["verdict"] == "Not Addressed"


def test_too_short_is_422(client):
    assert post(client, "Too short.").status_code == 422
    assert post(client, "x" * 5001).status_code == 422


@pytest.fixture
def isolated_startup(monkeypatch):
    """A second app startup replaces the module-level predictor; restore it after the test."""
    monkeypatch.setattr(server, "_predictor", server._predictor)
    monkeypatch.setattr(server, "_predictor_error", server._predictor_error)


def test_missing_model_is_503(monkeypatch, tmp_path, isolated_startup):
    monkeypatch.setattr(server, "PREDICT_MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(server.app) as c:
        r = post(c, COMPLIANT)
        assert r.status_code == 503
        assert "model file not found" in r.json()["detail"]


def test_missing_gate_is_503(monkeypatch, tmp_path, isolated_startup):
    monkeypatch.setattr(server, "PREDICT_GATE_PATH", tmp_path / "missing_gate.json")
    with TestClient(server.app) as c:
        r = post(c, COMPLIANT)
        assert r.status_code == 503
        assert "gate file not found" in r.json()["detail"]


def train_final_model_vectors(df):
    """Independent copy of train_final_model.py's input construction (own embedder instance)."""
    from sentence_transformers import SentenceTransformer
    art = joblib.load(ROOT / "models" / "context_classifier.joblib")
    taxonomy = json.loads((ROOT / "corpus" / "dpdp_taxonomy_final.json").read_text(encoding="utf-8"))
    tax_map = {item["taxonomy_id"]: item for item in taxonomy}
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    emb = embedder.encode(build_context_texts(df, tax_map), show_progress_bar=False, convert_to_numpy=True,
                          normalize_embeddings=True)
    feats = art["scaler"].transform(extract_actionability_features(df["clause_text"].values))
    return np.hstack([emb, feats])


def test_input_vector_matches_training(client):
    df = pd.read_csv(ROOT / "corpus" / "labeled_clauses_bootstrap.csv").sample(n=30, random_state=0)
    df = df.reset_index(drop=True)
    assert (df["best_match_taxonomy_id"] != "NONE").any() and (df["best_match_taxonomy_id"] == "NONE").any()
    ours = server._predictor.build_inputs(df[["app_name", "clause_text", "best_match_taxonomy_id"]])
    ref = train_final_model_vectors(df)
    assert ours.shape == ref.shape == (30, 392)
    assert np.allclose(ours, ref, atol=1e-6)


def test_predict_uses_gate_rule_as_mandate(client):
    """End to end: /api/predict probabilities = classifier on the training-style vector with the gate's rule."""
    p = server._predictor
    for text in (COMPLIANT, IRRELEVANT):
        body = post(client, text).json()
        rid = body["matched_rule"]["taxonomy_id"] if body["matched_rule"] else "NONE"
        df = pd.DataFrame([{"app_name": "Platform", "clause_text": text, "best_match_taxonomy_id": rid}])
        probs = p.clf.predict_proba(train_final_model_vectors(df))[0]
        for cls, v in body["probabilities"].items():
            assert abs(v - probs[list(p.clf.classes_).index(cls)]) < 1e-6
