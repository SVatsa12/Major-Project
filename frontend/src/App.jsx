import React, { useState, useEffect } from "react";
import { Gavel, Cpu, BarChart2, BookOpen, Search, Scale } from "lucide-react";
import "./index.css";
/* Real clauses from corpus/labeled_clauses_bootstrap.csv (src/inference/pick_demo_samples.py) */
import PREDICT_SAMPLES from "./predictSamples.json";

/* ─────────────────────────────────────────
   VERIFIED FALLBACK DATA (reports/platform_act_compliance_matrix.csv)
───────────────────────────────────────── */
const FALLBACK_MATRIX = [
  { platform: "WhatsApp", dpdpAct2023: 50.0, dpdpRules2025: 53.3, itAct2000: 35.7, final: 48.7 },
  { platform: "Google",   dpdpAct2023: 37.5, dpdpRules2025: 26.7, itAct2000: 35.7, final: 32.9 },
  { platform: "Snapchat", dpdpAct2023: 37.5, dpdpRules2025: 23.3, itAct2000: 14.3, final: 27.6 },
  { platform: "Telegram", dpdpAct2023: 37.5, dpdpRules2025: 23.3, itAct2000: 14.3, final: 27.6 },
  { platform: "Meta",     dpdpAct2023: 31.2, dpdpRules2025: 20.0, itAct2000: 21.4, final: 25.0 },
  { platform: "YouTube",  dpdpAct2023: 21.9, dpdpRules2025: 10.0, itAct2000: 21.4, final: 17.1 },
];

const SAMPLE_ORDER = ["compliant", "partial", "not_addressed"];
const API = "http://localhost:8000";

const ACT_RULE_COUNTS = {
  dpdpAct2023: 16,
  dpdpRules2025: 15,
  itAct2000: 7,
};

const REGULATORY_GAPS = [
  { label: "Automated decision making",           detail: "addressed by 1 of 6 platforms · 3 clauses",    severity: "high" },
  { label: "Significant Data Fiduciary duties",   detail: "addressed by 1 of 6 platforms · 2 clauses",    severity: "high" },
  { label: "Breach notification",                 detail: "missing on 3 of 6 platforms · 4 clauses",      severity: "medium" },
  { label: "Third-party data sharing",            detail: "missing on 2 of 6 platforms · 4 clauses",      severity: "medium" },
];

const VERDICT_COLORS = {
  "Compliant":           "var(--compliant)",
  "Partially Compliant": "var(--partial)",
  "Not Addressed":       "var(--unaddressed)",
};

const scoreColor = (v) =>
  v >= 25 ? "var(--compliant)" : v >= 10 ? "var(--partial)" : "var(--unaddressed)";

const scoreStampClass = (v) =>
  v >= 25 ? "stamp-compliant" : v >= 10 ? "stamp-partial" : "stamp-unaddressed";

/* FastAPI error body -> readable text (422 detail is a list of validation errors) */
const apiErrorText = (status, body) => {
  const d = body && body.detail;
  if (Array.isArray(d)) return d.map(e => e.msg || JSON.stringify(e)).join("; ");
  if (typeof d === "string") return d;
  return `Request failed (HTTP ${status})`;
};

/* Client-side actionability signal indicators aligned with src/training/feature_extraction.py */
function extractSignalIndicators(text) {
  const low = String(text || "").toLowerCase();
  const hasTimeline = /\b(\d+\s*(?:day|days|hour|hours|month|months|year|years|business\s+days)|within\s+\d+|promptly|immediately)\b/i.test(low);
  const hasUiPath = /(settings\s*>|account\s*>|privacy\s+settings|dashboard|menu|preferences|opt-out\s+link|click\s+here)/i.test(low);
  const hasContact = /([a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|grievance\s+officer|dpo|data\s+protection\s+officer|contact\s+us|support\s+portal)/i.test(low);
  const hedges = ["may", "might", "could", "endeavor", "attempt", "where feasible", "reasonable", "appropriate", "generally", "typically", "from time to time"];
  const hedgeHits = hedges.filter(h => low.includes(h));
  return [
    { label: "Timeline SLA",      active: hasTimeline, kind: hasTimeline ? "positive" : "neutral", detail: hasTimeline ? "Detected" : "Absent" },
    { label: "UI Mechanism",      active: hasUiPath,   kind: hasUiPath   ? "positive" : "neutral", detail: hasUiPath   ? "Detected" : "Absent" },
    { label: "Contact Channel",   active: hasContact,  kind: hasContact  ? "positive" : "neutral", detail: hasContact  ? "Detected" : "Absent" },
    { label: "Hedging Language",  active: hedgeHits.length > 0, kind: hedgeHits.length > 0 ? "warning" : "neutral", detail: hedgeHits.length > 0 ? `${hedgeHits.length} marker${hedgeHits.length > 1 ? "s" : ""}` : "None" },
  ];
}

/* 38-Rule Statutory Coverage Strip: 16 DPDP Act + 15 DPDP Rules + 7 IT Act */
function CoverageStrip({ dpdpAct2023, dpdpRules2025, itAct2000 }) {
  const segments = [
    { key: "act",   total: ACT_RULE_COUNTS.dpdpAct2023,   filled: Math.round((dpdpAct2023 / 100) * ACT_RULE_COUNTS.dpdpAct2023),     color: "var(--brass)",     label: "DPDP Act (16)" },
    { key: "rules", total: ACT_RULE_COUNTS.dpdpRules2025, filled: Math.round((dpdpRules2025 / 100) * ACT_RULE_COUNTS.dpdpRules2025), color: "var(--compliant)", label: "DPDP Rules (15)" },
    { key: "it",    total: ACT_RULE_COUNTS.itAct2000,     filled: Math.round((itAct2000 / 100) * ACT_RULE_COUNTS.itAct2000),         color: "var(--partial)",   label: "IT Act (7)" },
  ];

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6 }} title="38-Rule Statutory Coverage Strip (16 DPDP Act · 15 DPDP Rules · 7 IT Act)">
      {segments.map((seg) => (
        <div key={seg.key} style={{ display: "flex", gap: 1.5, alignItems: "center" }}>
          {Array.from({ length: seg.total }).map((_, idx) => (
            <span
              key={idx}
              style={{
                width: 4,
                height: 12,
                display: "inline-block",
                background: idx < seg.filled ? seg.color : "#1E1E22",
                border: idx < seg.filled ? "none" : "1px solid #27272A",
              }}
            />
          ))}
        </div>
      ))}
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("rankings");
  const [matrix, setMatrix] = useState(FALLBACK_MATRIX);
  const [metrics, setMetrics] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [predictError, setPredictError] = useState(null);
  const [clauseInput, setClauseInput] = useState(PREDICT_SAMPLES.compliant.text);
  const [sampleKey, setSampleKey] = useState("compliant");
  const [health, setHealth] = useState({ status: "loading", detail: "Connecting to the API…" });
  const [loading, setLoading] = useState(false);

  /* Poll /api/health until the prediction model is ready */
  useEffect(() => {
    let stopped = false, timer;
    const poll = async () => {
      try {
        const res = await fetch(`${API}/api/health`);
        const h = await res.json();
        if (stopped) return;
        setHealth(h);
        if (h.status === "loading") timer = setTimeout(poll, 1500);
      } catch {
        if (stopped) return;
        setHealth({ status: "loading", detail: "Waiting for the API at localhost:8000…" });
        timer = setTimeout(poll, 2500);
      }
    };
    poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, []);

  useEffect(() => {
    fetch(`${API}/api/statutory-matrix`)
      .then(r => r.json())
      .then(data => {
        if (data && data.length > 0) {
          setMatrix(data.map(row => ({
            platform:      row.Platform || row.platform,
            dpdpAct2023:   parseFloat(row["DPDP Act 2023"]) || 0,
            dpdpRules2025: parseFloat(row["DPDP Rules 2025"]) || 0,
            itAct2000:     parseFloat(row["IT Act 2000"]) || 0,
            final:         parseFloat(row["Combined Final %"]) || 0,
          })));
        }
      }).catch(() => {});

    fetch(`${API}/api/metrics`)
      .then(r => r.json())
      .then(setMetrics)
      .catch(() => {});
  }, []);

  const handleAnalyze = async () => {
    setLoading(true);
    setPrediction(null);
    setPredictError(null);
    try {
      const res = await fetch(`${API}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clause_text: clauseInput,
          app_name: sampleKey ? PREDICT_SAMPLES[sampleKey].app_name : "Platform",
        }),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) setPredictError(apiErrorText(res.status, body));
      else setPrediction(body);
    } catch (e) {
      setPredictError(`Could not reach the API at localhost:8000 (${e.message}).`);
    }
    setLoading(false);
  };

  const doPredictSample = (key) => {
    setClauseInput(PREDICT_SAMPLES[key].text);
    setSampleKey(key);
    setPrediction(null);
    setPredictError(null);
  };

  const modelReady = health.status === "ready";
  const meanAct   = matrix.reduce((s, r) => s + r.dpdpAct2023,   0) / matrix.length;
  const meanRules = matrix.reduce((s, r) => s + r.dpdpRules2025, 0) / matrix.length;
  const meanIt    = matrix.reduce((s, r) => s + r.itAct2000,     0) / matrix.length;
  const totalMean = matrix.reduce((s, r) => s + r.final,         0) / matrix.length;

  const macroF1Str  = metrics ? metrics.baseline.macro_f1.toFixed(4) : "0.7712";
  const accuracyStr = metrics ? `${(metrics.baseline.accuracy * 100).toFixed(2)}%` : "88.26%";
  const nClauses    = metrics ? metrics.baseline.n_clauses : 826;
  const signals     = extractSignalIndicators(clauseInput);

  const TABS = [
    { id: "rankings", label: "Rankings", icon: <BarChart2 size={12} /> },
    { id: "matrix",   label: "Matrix",   icon: <BookOpen  size={12} /> },
    { id: "predict",  label: "Predict",  icon: <Search    size={12} /> },
    { id: "models",   label: "Models",   icon: <Cpu       size={12} /> },
  ];

  const TELEMETRY_CELLS = [
    { label: "AUDITED PLATFORMS",     value: "06" },
    { label: "ACTIVE IN-SCOPE RULES", value: "28 / 38" },
    { label: "5-FOLD MACRO-F1",       value: macroF1Str },
    { label: "MODEL ACCURACY",        value: accuracyStr },
  ];

  return (
    <div style={{ minHeight: "100vh", backgroundColor: "var(--bg-void)", display: "flex", flexDirection: "column" }}>

      {/* ── HEADER ─────────────────────────────── */}
      <header
        style={{
          position: "sticky", top: 0, zIndex: 50,
          backgroundColor: "var(--bg-void)",
          padding: "18px 36px",
          borderBottom: "1px solid #27272A",
          display: "flex", alignItems: "center", justifyContent: "space-between",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{
            width: 30, height: 30,
            border: "1px solid var(--brass)",
            background: "var(--brass-dim)",
            display: "flex", alignItems: "center", justifyContent: "center",
            color: "var(--brass)",
          }}>
            <Scale size={15} />
          </div>
          <div>
            <div className="serif" style={{ fontSize: 17, fontWeight: 600, color: "var(--text-1)", lineHeight: 1.15, marginBottom: "6px" }}>
              Statutory Compliance Audit Terminal
            </div>
            <div className="mono" style={{ fontSize: 10, color: "var(--text-3)", letterSpacing: "0.08em", textTransform: "uppercase" }}>
              DPDP Act 2023 · DPDP Rules 2025 · IT Act 2000
            </div>
          </div>
        </div>

        <nav style={{ display: "flex", gap: 2 }}>
          {TABS.map(t => (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id)}
              className={`nav-tab ${activeTab === t.id ? "active" : "inactive"}`}
            >
              {t.icon}{t.label}
            </button>
          ))}
        </nav>

        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span className="mono" style={{ fontSize: 10, color: "var(--text-3)", letterSpacing: "0.06em", textTransform: "uppercase" }}>
            Updated 02 Dec 2026
          </span>
        </div>
      </header>

      {/* ── MAIN PAGE CONTAINER ────────────────── */}
      <main style={{ flex: 1, width: "100%", padding: "28px 36px", maxWidth: "1600px", margin: "0 auto" }}>

        {/* ── COMPACT TELEMETRY LEDGER ───────────── */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(4, 1fr)",
            border: "1px solid #27272A",
            background: "#111113",
            marginBottom: "28px",
          }}
        >
          {TELEMETRY_CELLS.map((cell, idx) => (
            <div
              key={cell.label}
              style={{
                padding: "20px 28px",
                borderRight: idx < 3 ? "1px solid #27272A" : "none",
              }}
            >
              <div
                className="mono"
                style={{
                  fontSize: "11px",
                  fontWeight: 600,
                  letterSpacing: "0.08em",
                  textTransform: "uppercase",
                  color: "#A1A1AA",
                  marginBottom: "8px",
                }}
              >
                {cell.label}
              </div>
              <div
                className="mono"
                style={{
                  fontSize: "24px",
                  fontWeight: 600,
                  lineHeight: 1.15,
                  color: idx === 1 ? "var(--brass)" : "#F4F4F5",
                }}
              >
                {cell.value}
              </div>
            </div>
          ))}
        </div>

        {/* ── RANKINGS TAB ──────────────────────── */}
        {activeTab === "rankings" && (
          <div className="tab-content" style={{ display: "grid", gridTemplateColumns: "1fr 330px", gap: 16 }}>

            {/* Monospace regulatory ledger table + 38-Rule Coverage Strip */}
            <div className="panel">
              <div className="panel-header">
                <div>
                  <div className="panel-kicker">Section I · Platform Ledger</div>
                  <div className="panel-title">Platform Compliance Rankings &amp; 38-Rule Coverage Strip</div>
                </div>
                <div className="mono" style={{ fontSize: 10, color: "var(--text-3)", display: "flex", gap: 12 }}>
                  <span><span style={{ color: "var(--brass)" }}>■</span> DPDP Act (16)</span>
                  <span><span style={{ color: "var(--compliant)" }}>■</span> DPDP Rules (15)</span>
                  <span><span style={{ color: "var(--partial)" }}>■</span> IT Act (7)</span>
                </div>
              </div>

              <div style={{ overflowX: "auto" }}>
                <table className="ledger-table">
                  <thead>
                    <tr>
                      <th style={{ width: 48 }}>Rank</th>
                      <th>Platform</th>
                      <th className="num">DPDP Act</th>
                      <th className="num">DPDP Rules</th>
                      <th className="num">IT Act</th>
                      <th>38-Rule Statutory Coverage Strip</th>
                      <th className="num">Combined</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...matrix].sort((a, b) => b.final - a.final).map((row, i) => (
                      <tr key={row.platform}>
                        <td className="mono" style={{ fontWeight: 700, color: i === 0 ? "var(--brass)" : "var(--text-3)" }}>
                          {String(i + 1).padStart(2, "0")}
                        </td>
                        <td style={{ fontWeight: 600, color: "var(--text-1)" }}>{row.platform}</td>
                        <td className="num" style={{ color: scoreColor(row.dpdpAct2023) }}>{row.dpdpAct2023.toFixed(1)}%</td>
                        <td className="num" style={{ color: scoreColor(row.dpdpRules2025) }}>{row.dpdpRules2025.toFixed(1)}%</td>
                        <td className="num" style={{ color: scoreColor(row.itAct2000) }}>{row.itAct2000.toFixed(1)}%</td>
                        <td>
                          <CoverageStrip
                            dpdpAct2023={row.dpdpAct2023}
                            dpdpRules2025={row.dpdpRules2025}
                            itAct2000={row.itAct2000}
                          />
                        </td>
                        <td className="num">
                          <span className={`stamp ${scoreStampClass(row.final)}`}>
                            {row.final.toFixed(1)}%
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Right column: Statutory Means + Gaps */}
            <div style={{ display: "flex", flexDirection: "column", gap: "24px" }}>
              <div className="panel">
                <div className="panel-header">
                  <div>
                    <div className="panel-kicker">Mean Coverage</div>
                    <div className="panel-title">Framework Averages</div>
                  </div>
                  <Gavel size={14} style={{ color: "var(--brass)" }} />
                </div>
                <div style={{ padding: "14px 18px", display: "flex", flexDirection: "column", gap: 10 }}>
                  {[
                    { name: "DPDP Act 2023 (16 rules)",   val: meanAct,   color: "var(--brass)" },
                    { name: "DPDP Rules 2025 (15 rules)", val: meanRules, color: "var(--compliant)" },
                    { name: "IT Act 2000 (7 rules)",      val: meanIt,    color: "var(--partial)" },
                  ].map((item) => (
                    <div key={item.name}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4, fontSize: 11.5 }}>
                        <span style={{ color: "var(--text-2)" }}>{item.name}</span>
                        <span className="mono" style={{ fontWeight: 700, color: item.color }}>{item.val.toFixed(1)}%</span>
                      </div>
                      <div style={{ height: 4, background: "#1E1E22" }}>
                        <div style={{ width: `${Math.min(item.val, 100)}%`, height: "100%", background: item.color }} />
                      </div>
                    </div>
                  ))}
                  <div style={{ borderTop: "1px solid var(--border)", paddingTop: 10, marginTop: 4, display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
                    <span className="mono" style={{ fontSize: 10, color: "var(--text-3)", letterSpacing: "0.08em" }}>OVERALL MEAN</span>
                    <span className="mono" style={{ fontSize: 20, fontWeight: 700, color: scoreColor(totalMean) }}>
                      {totalMean.toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>

              <div className="panel" style={{ flex: 1 }}>
                <div className="panel-header">
                  <div>
                    <div className="panel-kicker">Audit Findings</div>
                    <div className="panel-title">Critical Statutory Gaps</div>
                  </div>
                </div>
                <div style={{ padding: "16px 18px", display: "flex", flexDirection: "column", gap: "14px" }}>
                  {REGULATORY_GAPS.map((g, i) => (
                    <div key={i} style={{
                      padding: "10px 12px",
                      background: "var(--bg-void)",
                      border: "1px solid var(--border)",
                      borderLeft: `3px solid ${g.severity === "high" ? "var(--unaddressed)" : "var(--partial)"}`,
                    }}>
                      <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-1)", marginBottom: 2 }}>{g.label}</div>
                      <div className="mono" style={{ fontSize: 10.5, color: "var(--text-3)" }}>{g.detail}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ── MATRIX TAB ────────────────────────── */}
        {activeTab === "matrix" && (
          <div className="tab-content">
            <div className="panel">
              <div className="panel-header">
                <div>
                  <div className="panel-kicker">Section II · Statutory Matrix</div>
                  <div className="panel-title">Multi-Act Compliance Ledger (%)</div>
                </div>
                <div className="mono" style={{ display: "flex", gap: 14, fontSize: 10, color: "var(--text-3)" }}>
                  <span><span style={{ color: "var(--compliant)" }}>●</span> ≥ 25% HIGH</span>
                  <span><span style={{ color: "var(--partial)" }}>●</span> 10–25% PARTIAL</span>
                  <span><span style={{ color: "var(--unaddressed)" }}>●</span> &lt; 10% LOW</span>
                </div>
              </div>

              <div style={{ overflowX: "auto" }}>
                <table className="ledger-table">
                  <thead>
                    <tr>
                      <th>Platform</th>
                      <th className="num">DPDP Act 2023 (16)</th>
                      <th className="num">DPDP Rules 2025 (15)</th>
                      <th className="num">IT Act 2000 (7)</th>
                      <th className="num">Combined Final %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...matrix].sort((a, b) => b.final - a.final).map((row) => (
                      <tr key={row.platform}>
                        <td style={{ fontWeight: 600, color: "var(--text-1)" }}>{row.platform}</td>
                        {[row.dpdpAct2023, row.dpdpRules2025, row.itAct2000].map((v, ci) => (
                          <td key={ci} className="num">
                            <div style={{ display: "inline-flex", alignItems: "center", gap: 10, justifyContent: "flex-end" }}>
                              <div style={{ width: 64, height: 4, background: "#1E1E22" }}>
                                <div style={{ width: `${Math.min((v / 60) * 100, 100)}%`, height: "100%", background: scoreColor(v) }} />
                              </div>
                              <span style={{ color: scoreColor(v), fontWeight: 600, minWidth: 44 }}>{v.toFixed(1)}%</span>
                            </div>
                          </td>
                        ))}
                        <td className="num">
                          <span className={`stamp ${scoreStampClass(row.final)}`}>{row.final.toFixed(1)}%</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* ── PREDICT TAB (LEGAL BRIEF ANALYZER) ── */}
        {activeTab === "predict" && (
          <div className="tab-content" style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>

            {/* Left: Legal Brief Input */}
            <div className="panel">
              <div className="panel-header">
                <div>
                  <div className="panel-kicker">Section III · Clause Dossier</div>
                  <div className="panel-title">Policy Clause Input</div>
                </div>
                <span className={`stamp ${modelReady ? "stamp-compliant" : health.status === "error" ? "stamp-unaddressed" : "stamp-partial"}`}>
                  {modelReady ? "API READY" : health.status === "error" ? "API ERROR" : "LOADING"}
                </span>
              </div>

              <div style={{ padding: 18 }}>
                <textarea
                  className="clause-input"
                  value={clauseInput}
                  onChange={e => { setClauseInput(e.target.value); setSampleKey(null); }}
                  placeholder="Paste a privacy policy clause here (minimum 20 characters)..."
                />

                {/* Actionability signal indicator pills */}
                <div style={{ marginTop: 12 }}>
                  <div className="mono" style={{ fontSize: 10, color: "var(--text-3)", letterSpacing: "0.08em", marginBottom: 6 }}>
                    DETECTED ACTIONABILITY SIGNALS
                  </div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                    {signals.map(sig => {
                      const cls = sig.kind === "positive" ? "stamp-compliant" : sig.kind === "warning" ? "stamp-partial" : "";
                      return (
                        <span key={sig.label} className={`stamp ${cls}`} style={{ color: cls ? undefined : "var(--text-3)" }}>
                          {sig.label}: {sig.detail}
                        </span>
                      );
                    })}
                  </div>
                </div>

                <button
                  className="btn-terminal"
                  onClick={handleAnalyze}
                  disabled={loading || !modelReady}
                  style={{ marginTop: 14 }}
                >
                  {!modelReady ? (health.status === "error" ? "Model Unavailable" : "Model Loading…")
                    : loading ? "Analyzing Dossier…" : "Analyze Statutory Clause →"}
                </button>

                {!modelReady && (
                  <div role="status" className="mono" style={{ marginTop: 8, fontSize: 11, color: health.status === "error" ? "var(--unaddressed)" : "var(--text-3)" }}>
                    {health.detail}
                  </div>
                )}

                <div style={{ marginTop: 16, borderTop: "1px solid var(--border)", paddingTop: 14 }}>
                  <div className="mono" style={{ fontSize: 10, color: "var(--text-3)", letterSpacing: "0.08em", marginBottom: 8 }}>
                    LOAD VERIFIED CORPUS SAMPLES
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 8 }}>
                    {SAMPLE_ORDER.map(key => {
                      const s = PREDICT_SAMPLES[key];
                      const active = sampleKey === key;
                      return (
                        <button
                          key={key}
                          className="btn-sample"
                          onClick={() => doPredictSample(key)}
                          aria-pressed={active}
                          style={{ borderColor: active ? VERDICT_COLORS[s.label] : undefined }}
                        >
                          <div className="mono" style={{ fontSize: 10.5, fontWeight: 700, color: VERDICT_COLORS[s.label] }}>
                            {s.label}
                          </div>
                          <div style={{ fontSize: 10.5, color: "var(--text-3)", marginTop: 2 }}>
                            {s.app_name}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>

            {/* Right: Legal Brief Analysis Output */}
            <div className="panel">
              <div className="panel-header">
                <div>
                  <div className="panel-kicker">Adjudication Output</div>
                  <div className="panel-title">Statutory Verdict &amp; Evidence</div>
                </div>
                {prediction && (
                  <span className={`stamp ${
                    prediction.verdict === "Compliant" ? "stamp-compliant"
                    : prediction.verdict === "Partially Compliant" ? "stamp-partial"
                    : "stamp-unaddressed"
                  }`}>
                    {prediction.verdict}
                  </span>
                )}
              </div>

              <div style={{ padding: 18 }}>
                {predictError ? (
                  <div role="alert" style={{
                    background: "var(--unaddressed-dim)",
                    border: "1px solid rgba(239, 68, 68, 0.35)",
                    padding: "12px 14px",
                    color: "var(--unaddressed)",
                    fontSize: 12.5,
                  }}>
                    <div className="mono" style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.08em", marginBottom: 4 }}>API ERROR</div>
                    {predictError}
                  </div>
                ) : prediction ? (() => {
                  const rule = prediction.matched_rule;
                  const gate = prediction.gate || {};
                  const verdictStamp =
                    prediction.verdict === "Compliant" ? "stamp-compliant"
                    : prediction.verdict === "Partially Compliant" ? "stamp-partial"
                    : "stamp-unaddressed";

                  return (
                    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                      {/* Verdict Stamp & Matched Rule Badge */}
                      <div style={{
                        padding: 14,
                        background: "var(--bg-void)",
                        border: "1px solid var(--border)",
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 12,
                      }}>
                        <div>
                          <div className="mono" style={{ fontSize: 10, color: "var(--text-3)", letterSpacing: "0.08em", marginBottom: 4 }}>
                            STATUTORY DETERMINATION
                          </div>
                          <div className="serif" style={{ fontSize: 22, fontWeight: 600, color: VERDICT_COLORS[prediction.verdict] }}>
                            {prediction.verdict}
                          </div>
                        </div>
                        <span className={`stamp ${verdictStamp}`} style={{ fontSize: 11, padding: "5px 12px" }}>
                          {prediction.verdict}
                        </span>
                      </div>

                      {/* Probability distribution bar */}
                      <div style={{ padding: 14, background: "var(--bg-void)", border: "1px solid var(--border)" }}>
                        <div className="mono" style={{ fontSize: 10, color: "var(--text-3)", letterSpacing: "0.08em", marginBottom: 10 }}>
                          CLASS PROBABILITY DISTRIBUTION
                        </div>
                        <div style={{ display: "flex", height: 8, width: "100%", marginBottom: 12, border: "1px solid var(--border)" }}>
                          {["Compliant", "Partially Compliant", "Not Addressed"].map(cls => {
                            const p = (prediction.probabilities?.[cls] ?? 0) * 100;
                            return <div key={cls} style={{ width: `${p}%`, background: VERDICT_COLORS[cls] }} />;
                          })}
                        </div>
                        {["Compliant", "Partially Compliant", "Not Addressed"].map(cls => {
                          const p = (prediction.probabilities?.[cls] ?? 0) * 100;
                          return (
                            <div key={cls} style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
                              <span style={{ fontSize: 12, color: cls === prediction.verdict ? "var(--text-1)" : "var(--text-2)", fontWeight: cls === prediction.verdict ? 600 : 400 }}>
                                {cls}
                              </span>
                              <span className="mono" style={{ fontSize: 12, fontWeight: 700, color: VERDICT_COLORS[cls] }}>
                                {p.toFixed(1)}%
                              </span>
                            </div>
                          );
                        })}
                        {prediction.thresholds && (
                          <div className="mono" style={{ fontSize: 10.5, color: "var(--text-3)", marginTop: 8, borderTop: "1px solid var(--border)", paddingTop: 8 }}>
                            Thresholds: Compliant ≥ {prediction.thresholds.compliant} · Partial ≥ {prediction.thresholds.partial}
                          </div>
                        )}
                      </div>

                      {/* Matched statutory rule */}
                      <div style={{ padding: 14, background: "var(--bg-void)", border: "1px solid var(--border)" }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                          <span className="mono" style={{ fontSize: 10, color: "var(--text-3)", letterSpacing: "0.08em" }}>
                            MATCHED STATUTORY RULE
                          </span>
                          {rule && <span className="stamp stamp-brass">{rule.taxonomy_id}</span>}
                        </div>
                        {rule ? (
                          <>
                            <div className="mono" style={{ fontSize: 12, fontWeight: 700, color: "var(--brass)", marginBottom: 4 }}>
                              {rule.act} · {rule.category}
                            </div>
                            <div style={{ fontSize: 12.5, color: "var(--text-2)", lineHeight: 1.55 }}>{rule.requirement}</div>
                          </>
                        ) : (
                          <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>General Policy mandate (no specific statutory rule triggered).</div>
                        )}
                        {typeof gate.probability === "number" && (
                          <div className="mono" style={{ fontSize: 10.5, color: "var(--text-3)", marginTop: 10, borderTop: "1px solid var(--border)", paddingTop: 8 }}>
                            Gate {gate.type}: P={gate.probability.toFixed(3)} · τ={Number(gate.threshold).toFixed(3)} · {gate.passed ? "PASSED" : "NOT PASSED"}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })() : (
                  <div style={{ minHeight: 280, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", color: "var(--text-3)", gap: 8 }}>
                    <Search size={24} style={{ opacity: 0.4 }} />
                    <div className="mono" style={{ fontSize: 11.5 }}>SUBMIT A CLAUSE TO INSPECT VERDICT, PROBABILITIES &amp; MATCHED RULE</div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ── MODELS TAB ────────────────────────── */}
        {activeTab === "models" && (
          <div className="tab-content" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div className="panel">
              <div className="panel-header">
                <div>
                  <div className="panel-kicker">Section IV · Model Verification</div>
                  <div className="panel-title">{metrics ? metrics.primary_model.name : "MiniLM-L6-v2 + 8 Actionability Features"}</div>
                </div>
                <span className="stamp stamp-compliant">PRODUCTION · 5-FOLD CV</span>
              </div>

              <div style={{ padding: 18 }}>
                <div className="mono" style={{ fontSize: 11.5, color: "var(--text-3)", marginBottom: 16 }}>
                  Stratified 5-fold cross-validation with leak-free inner-CV threshold calibration across {nClauses} labelled privacy clauses (771 qwen3:8b + 55 manual INGESTED*).
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", border: "1px solid var(--border)" }}>
                  {[
                    { label: "CV Accuracy",            value: accuracyStr, color: "var(--compliant)", sub: "5-fold mean (826 clauses)" },
                    { label: "Macro-F1",               value: macroF1Str,  color: "var(--brass)",     sub: metrics && metrics.baseline.macro_f1_std != null ? `± ${metrics.baseline.macro_f1_std.toFixed(4)} across folds` : "± 0.0398 across folds" },
                    { label: "F1 Not Addressed",       value: metrics ? metrics.baseline.per_class_f1["Not Addressed"].toFixed(4) : "0.9614", color: "var(--compliant)", sub: "support: 586" },
                    { label: "F1 Partially Compliant", value: metrics ? metrics.baseline.per_class_f1["Partially Compliant"].toFixed(4) : "0.7405", color: "var(--partial)", sub: `F1 Compliant ${metrics ? metrics.baseline.per_class_f1["Compliant"].toFixed(4) : "0.6082"} (97)` },
                  ].map((m, idx) => (
                    <div key={m.label} style={{ padding: "16px 18px", borderRight: idx < 3 ? "1px solid var(--border)" : "none", background: "var(--bg-void)" }}>
                      <div className="mono" style={{ fontSize: 10, color: "var(--text-3)", letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 8 }}>{m.label}</div>
                      <div className="mono" style={{ fontSize: 26, fontWeight: 700, color: m.color, marginBottom: 4 }}>{m.value}</div>
                      <div className="mono" style={{ fontSize: 10.5, color: "var(--text-3)" }}>{m.sub}</div>
                    </div>
                  ))}
                </div>

                <div style={{ marginTop: 16, padding: 14, background: "var(--bg-void)", border: "1px solid var(--border)" }}>
                  <div className="mono" style={{ fontSize: 10, color: "var(--brass)", letterSpacing: "0.08em", marginBottom: 6 }}>
                    ARCHITECTURE &amp; GATE V2 SPECIFICATION
                  </div>
                  <div className="mono" style={{ fontSize: 11.5, color: "var(--text-2)", lineHeight: 1.7 }}>
                    • Classifier: 384-d L2-normalized all-MiniLM-L6-v2 + 8 RobustScaler actionability features → multinomial LogisticRegression (C=1.0, τ_c=0.55, τ_p=0.40)<br />
                    • Runtime Gate v2: Trained on 771 natural policy clauses (185 positive / 586 negative) · Balanced Accuracy 0.7873 · ROC-AUC 0.8678
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* ── FOOTER ────────────────────────────── */}
      <footer style={{
        borderTop: "1px solid var(--border)",
        background: "var(--bg-surface)",
        padding: "11px 24px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        fontSize: 11,
        color: "var(--text-3)",
      }}>
        <div className="mono" style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ width: 6, height: 6, background: "var(--compliant)", display: "inline-block" }} />
          <span>Production · MiniLM-L6-v2 + 8 features · Macro-F1 <strong style={{ color: "var(--text-1)" }}>{macroF1Str}</strong></span>
        </div>
        <span className="mono">Taxonomy v38 · 28 in-scope · Corpus 826 clauses (771 qwen3:8b + 55 manual)</span>
      </footer>
    </div>
  );
}
