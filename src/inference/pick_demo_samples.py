"""
Pick the predict tab's three demo clauses -> frontend/src/predictSamples.json

One real clause per class, verbatim from corpus/labeled_clauses_bootstrap.csv (label_status not INGESTED),
for which /api/predict's verdict (current predictor, gate v2, with the clause's own app_name) equals the
stored label. Candidates: 80-450 characters (readable in the demo), shuffled with random_state=42 and tried
in that order; the first match is kept. The number of clauses tried is recorded, so it is visible that these
are selected examples, not a sample of typical accuracy.

Run: python -m src.inference.pick_demo_samples
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.predictor import Predictor  # noqa: E402

CORPUS = ROOT / "corpus" / "labeled_clauses_bootstrap.csv"
OUT = ROOT / "frontend" / "src" / "predictSamples.json"
KEYS = {"Compliant": "compliant", "Partially Compliant": "partial", "Not Addressed": "not_addressed"}


def main():
    p = Predictor()
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    df = df[~df["label_status"].str.startswith("INGESTED")]
    df = df[df["clause_text"].str.len().between(80, 450)]
    samples = {}
    for label, key in KEYS.items():
        pool = df[df["verdict"] == label].sample(frac=1.0, random_state=42)
        for tried, r in enumerate(pool.to_dict(orient="records"), 1):
            res = p.predict(r["clause_text"], r["app_name"])
            if res["verdict"] == label:
                samples[key] = {"label": label, "clause_id": r["clause_id"], "app_name": r["app_name"],
                                "source_document": r["source_document"], "text": r["clause_text"],
                                "tried": tried, "pool": len(pool)}
                print(f"{label}: {r['clause_id']} ({r['app_name']}, {r['source_document']}) after {tried} tried "
                      f"of {len(pool)}; probs {({k: round(v, 3) for k, v in res['probabilities'].items()})}; "
                      f"gate p={res['gate']['probability']:.3f}")
                break
        else:
            raise SystemExit(f"no {label} clause where the endpoint agrees with the stored label")
    OUT.write_text(json.dumps(samples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
