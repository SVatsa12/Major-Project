"""
Tests for POST /api/predict and GET /api/health (src/api/server.py + src/inference/predictor.py).

Run: python -m pytest tests/test_predict.py -v
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import server  # noqa: E402
from src.inference import predictor as predictor_mod  # noqa: E402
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
SAMPLES = json.loads((ROOT / "frontend" / "src" / "predictSamples.json").read_text(encoding="utf-8"))


def wait_until_loaded(c, timeout=300):
    """The model loads in a background thread; poll /api/health until it is no longer loading."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = c.get("/api/health").json()
        if h["status"] != "loading":
            return h
        time.sleep(0.25)
    raise AssertionError("model still loading after timeout")


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as c:  # runs the lifespan: model loaded once
        h = wait_until_loaded(c)
        assert h["status"] == "ready", h
        yield c


@pytest.fixture
def isolated_startup(monkeypatch):
    """A second app startup replaces the module-level predictor state; restore it after the test."""
    for name in ("_predictor", "_predictor_error", "_predictor_status"):
        monkeypatch.setattr(server, name, getattr(server, name))


def post(client, text, **kw):
    return client.post("/api/predict", json={"clause_text": text, **kw})


def check_shape(body):
    assert body["verdict"] in LABELS
    assert set(body["probabilities"]) == LABELS
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6
    assert set(body["thresholds"]) == {"compliant", "partial"}
    g = body["gate"]
    assert set(g) == {"type", "probability", "threshold", "passed"} and g["type"] == "v2"
    assert 0.0 <= g["probability"] <= 1.0 and g["passed"] == (g["probability"] >= g["threshold"])
    assert body["model"] == "context_classifier (MiniLM + 8 actionability features + LR)"
    if g["passed"]:
        assert set(body["matched_rule"]) == {"taxonomy_id", "act", "category", "requirement"}
    else:
        assert body["matched_rule"] is None
    # verdict follows the training decision rule
    p, t = body["probabilities"], body["thresholds"]
    expected = ("Compliant" if p["Compliant"] >= t["compliant"]
                else "Partially Compliant" if p["Partially Compliant"] >= t["partial"] else "Not Addressed")
    assert body["verdict"] == expected


# --- startup / health ------------------------------------------------------------------------------

def test_health_ready_with_gate_v2(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ready" and "gate v2" in h["detail"]
    p = server._predictor
    assert p.gate_type == "v2" and isinstance(p.gate, predictor_mod.GateV2)
    art = joblib.load(predictor_mod.GATE_V2_PATH)
    assert p.gate.threshold == pytest.approx(art["threshold"])
    assert {"gate_v2", "cosine_gate"} <= set(art["cv_metrics"])


def test_health_loading_then_ready(monkeypatch, isolated_startup):
    """While the loader runs, /api/health says loading and /api/predict answers 503."""
    import threading
    release = threading.Event()
    real = predictor_mod.Predictor

    def slow_predictor(*a, **kw):
        release.wait(30)
        return real(*a, **kw)
    monkeypatch.setattr(predictor_mod, "Predictor", slow_predictor)
    with TestClient(server.app) as c:
        assert c.get("/api/health").json()["status"] == "loading"
        r = post(c, COMPLIANT)
        assert r.status_code == 503 and "still loading" in r.json()["detail"]
        release.set()
        assert wait_until_loaded(c)["status"] == "ready"
        assert post(c, COMPLIANT).status_code == 200


def test_missing_model_is_503(monkeypatch, tmp_path, isolated_startup):
    monkeypatch.setattr(server, "PREDICT_MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(server.app) as c:
        h = wait_until_loaded(c)
        assert h["status"] == "error" and "model file not found" in h["detail"]
        r = post(c, COMPLIANT)
        assert r.status_code == 503
        assert "model file not found" in r.json()["detail"]
        assert c.get("/api/metrics").status_code == 200   # other endpoints unaffected


def test_missing_gate_is_503(monkeypatch, tmp_path, isolated_startup):
    monkeypatch.setattr(server, "PREDICT_GATE_PATH", tmp_path / "missing_gate.joblib")
    with TestClient(server.app) as c:
        assert wait_until_loaded(c)["status"] == "error"
        r = post(c, COMPLIANT)
        assert r.status_code == 503
        assert "gate file not found" in r.json()["detail"]


# --- predictions ----------------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [(COMPLIANT, "Compliant"), (PARTIAL, "Partially Compliant"),
                                           (IRRELEVANT, "Not Addressed")], ids=["compliant", "partial", "irrelevant"])
def test_written_clauses(client, text, expected):
    r = post(client, text)
    assert r.status_code == 200, r.text
    body = r.json()
    check_shape(body)
    print(f"\n{expected}:", json.dumps(body, indent=1))
    assert body["verdict"] == expected


@pytest.mark.parametrize("key", ["compliant", "partial", "not_addressed"])
def test_demo_samples_return_their_label(client, key):
    s = SAMPLES[key]
    row = pd.read_csv(ROOT / "corpus" / "labeled_clauses_bootstrap.csv", dtype=str,
                      keep_default_na=False).set_index("clause_id").loc[s["clause_id"]]
    assert row["clause_text"] == s["text"] and row["verdict"] == s["label"]       # verbatim, real row
    assert not row["label_status"].startswith("INGESTED")
    assert (row["app_name"], row["source_document"]) == (s["app_name"], s["source_document"])
    body = post(client, s["text"], app_name=s["app_name"]).json()
    check_shape(body)
    print(f"\nSAMPLE {key}:", json.dumps({k: body[k] for k in ("verdict", "probabilities", "gate")}))
    assert body["verdict"] == s["label"]


def test_too_short_is_422(client):
    assert post(client, "Too short.").status_code == 422
    assert post(client, "x" * 5001).status_code == 422


def test_gate_failure_uses_general_policy(client):
    p = server._predictor
    g = p.gate(IRRELEVANT)
    assert not g.passed and g.taxonomy_id == "NONE"


def test_gate_pass_without_candidates_falls_back_to_all_rules(client, monkeypatch):
    p = server._predictor
    monkeypatch.setattr(predictor_mod.lpc, "select_candidate_rules", lambda text, tax: [])
    monkeypatch.setattr(p.gate, "threshold", 0.0)   # force a pass
    g = p.gate(COMPLIANT)
    assert g.passed and g.rule is not None
    vec = predictor_mod.encode(p.embedder, [COMPLIANT])[0]
    sims = {r["taxonomy_id"]: float(np.dot(vec, p.gate.rules.test_vecs[r["taxonomy_id"]])) for r in p.taxonomy}
    assert g.rule["taxonomy_id"] == max(sims, key=sims.get)


# --- input parity with train_final_model.py ---------------------------------------------------------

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
