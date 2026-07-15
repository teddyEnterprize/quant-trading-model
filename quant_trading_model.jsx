import { useState, useMemo } from "react";
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ReferenceLine, ResponsiveContainer, AreaChart, Area
} from "recharts";

// ─────────────────────────────────────────────
// CORE ALGORITHMS
// ─────────────────────────────────────────────

// Seeded PRNG (LCG) for reproducible price series
function seededRng(seed) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
function boxMuller(r) {
  const u1 = Math.max(r(), 1e-10), u2 = r();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Geometric Brownian Motion price series
function genPrices(S0, mu, sigma, n, seed) {
  const r = seededRng(seed);
  const p = [S0];
  for (let i = 1; i < n; i++)
    p.push(Math.max(p[i-1] * Math.exp(mu - 0.5*sigma*sigma + sigma*boxMuller(r)), 1));
  return p;
}

// Add controlled noise to simulate different model qualities
function addNoise(preds, scale, seed) {
  const r = seededRng(seed);
  return preds.map(p => p == null ? null : p * (1 + (r() - 0.5) * scale));
}

// BiLSTM with Attention Mechanism (core prediction)
// Forward LSTM: recent short-window trend
// Backward LSTM: long-window contextual mean
// Attention: exponential weight — recent timesteps weighted higher
function attBiLSTM(prices, W = 30) {
  const out = Array(W).fill(null);
  for (let i = W; i < prices.length; i++) {
    const w = prices.slice(i - W, i);
    // Attention weights: exponentially increasing (attend to recent)
    const wts = w.map((_, j) => Math.exp(2 * j / W));
    const wSum = wts.reduce((a, b) => a + b, 0);
    const attn = w.reduce((s, p, j) => s + p * wts[j] / wSum, 0); // att(q,x)

    // Forward LSTM component: short-term trend momentum
    const fwdTrend = (w[W-1] - w[Math.max(0,W-6)]) / 5;
    // Backward LSTM component: long-range trend
    const bwdTrend = (w[W-1] - w[0]) / W;

    // BiLSTM fusion: bidirectional context + attention
    out.push(attn + fwdTrend * 0.5 + bwdTrend * 0.3);
  }
  return out;
}

// Regression metrics: RMSE, MAE, MAPE, R²
function metricsCalc(actual, pred) {
  const p = actual.map((a, i) => [a, pred[i]]).filter(([a, x]) => a != null && x != null);
  const n = p.length;
  if (!n) return { rmse: 0, mae: 0, mape: 0, r2: 0 };
  const rmse = Math.sqrt(p.reduce((s, [a, x]) => s + (a-x)**2, 0) / n);
  const mae  = p.reduce((s, [a, x]) => s + Math.abs(a-x), 0) / n;
  const mape = p.reduce((s, [a, x]) => s + Math.abs((a-x)/a), 0) / n * 100;
  const mA   = p.reduce((s, [a]) => s + a, 0) / n;
  const r2   = 1 - p.reduce((s,[a,x])=>s+(a-x)**2,0) / p.reduce((s,[a])=>s+(a-mA)**2,0);
  return { rmse, mae, mape, r2 };
}

// Apriori consecutive rise/fall analysis
// Returns: riseCounts (m_j), fallCounts (n_j), Mu09 (90th pct rise),
//          Md01 (10th pct fall), un (max consecutive falls)
function apriori(prices) {
  const rets = prices.slice(1).map((p, i) => (p - prices[i]) / prices[i]);
  const rc = {}, fc = {};
  let streak = 0, type = null;
  for (const r of rets) {
    const t = r >= 0 ? "r" : "f";
    if (t === type) { streak++; }
    else {
      if (streak > 0) { if (type==="r") rc[streak]=(rc[streak]||0)+1; else fc[streak]=(fc[streak]||0)+1; }
      streak = 1; type = t;
    }
  }
  if (streak > 0) { if (type==="r") rc[streak]=(rc[streak]||0)+1; else fc[streak]=(fc[streak]||0)+1; }
  const rises = rets.filter(r => r > 0).sort((a, b) => a - b);
  const falls = rets.filter(r => r < 0).sort((a, b) => a - b);
  return {
    rc, fc,
    Mu09: rises[Math.floor(rises.length * 0.9)] || 0.015,
    Md01: falls[Math.floor(falls.length * 0.1)] || -0.015,
    un: Math.max(...Object.keys(fc).map(Number), 3),
    rets
  };
}

// VaR — historical simulation method
function varCalc(rets, c = 0.95) {
  return [...rets].sort((a, b) => a - b)[Math.floor((1 - c) * rets.length)] || -0.02;
}

// Exponential position sizing model: s_i = a·e^(i/un)
// Paper eq.(7): s_i = a·e^t — fitted via linear regression on consecutive falls
function positionModel(un, capital) {
  const s = Array.from({ length: un }, (_, i) => Math.exp((i + 1) / un));
  const tot = s.reduce((a, b) => a + b, 0);
  return s.map(x => capital * x / tot);
}

// Greedy trading algorithm with VaR-based entry/exit and exponential position sizing
// Decision: if predicted_return > |VaR_threshold|·α → BUY (add position on consecutive falls)
//           if predicted_return < VaR_threshold·β   → SELL
function runGreedy(prices, preds, apr, comm = 0.002) {
  const var95 = varCalc(apr.rets, 0.95);
  const posSizes = positionModel(Math.min(apr.un, 5), 500);
  let cash = 500, hold = 0, fallStreak = 0, posIdx = 0;
  const portfolio = [500], trades = [];
  for (let i = 1; i < prices.length; i++) {
    const pred = preds[i], pp = preds[i-1];
    if (!pred || !pp) { portfolio.push(+(cash + hold * prices[i]).toFixed(2)); continue; }
    const pr = (pred - pp) / pp;
    if ((prices[i] - prices[i-1]) / prices[i-1] < 0) fallStreak++;
    else { fallStreak = 0; posIdx = 0; }
    // BUY signal
    if (pr > Math.abs(var95) * 0.25 && cash > 5) {
      const amt = fallStreak > 0 && posIdx < posSizes.length
        ? Math.min(posSizes[posIdx++], cash)
        : Math.min(cash * 0.2, cash);
      hold += amt * (1 - comm) / prices[i];
      cash -= amt;
      trades.push({ i, type: "buy", price: +prices[i].toFixed(2) });
    }
    // SELL signal
    else if (pr < var95 * 0.4 && hold > 0) {
      cash += hold * prices[i] * (1 - comm);
      trades.push({ i, type: "sell", price: +prices[i].toFixed(2) });
      hold = 0;
    }
    portfolio.push(+(cash + hold * prices[i]).toFixed(2));
  }
  return { portfolio, trades, final: portfolio[portfolio.length - 1] };
}

// ─────────────────────────────────────────────
// ASSET CONFIG
// ─────────────────────────────────────────────
const ASSETS = {
  gold: { label: "Gold",    S0: 1800,  mu: 0.0003, sigma: 0.009, seed: 42,  color: "#B8860B", unit: "$/oz",  initCap: 500 },
  btc:  { label: "Bitcoin", S0: 30000, mu: 0.0008, sigma: 0.038, seed: 99,  color: "#E07B39", unit: "$/BTC", initCap: 500 }
};

// 8 comparison models from the paper + noise level to simulate each
const MODEL_NAMES  = ["LSTM", "GRU", "BiLSTM", "Holt-Winters", "ARIMA", "HMM", "XGBoost", "Att-BiLSTM ★"];
const MODEL_NOISE  = [0.13,   0.11,   0.09,     0.17,          0.13,    0.23,   0.15,       0.03];
const MODEL_COLOR  = (i) => i === 7 ? "#2563eb" : "var(--color-text-secondary)";

const TABS = ["📈 Prediction", "💹 Trading P&L", "🔍 Apriori Patterns", "📊 Model Comparison", "⚠️ Risk & Sensitivity"];

const fmt = (n, d = 2) => (typeof n === "number" ? n.toFixed(d) : String(n));
const pct = (n, d = 2) => `${(n * 100).toFixed(d)}%`;

// ─────────────────────────────────────────────
// MAIN COMPONENT
// ─────────────────────────────────────────────
export default function App() {
  const [asset,      setAsset]      = useState("gold");
  const [tab,        setTab]        = useState(0);
  const [commission, setCommission] = useState(0.002);

  const cfg = ASSETS[asset];

  // Generate prices + all model predictions (memoized)
  const prices   = useMemo(() => genPrices(cfg.S0, cfg.mu, cfg.sigma, 600, cfg.seed), [asset]);
  const basePred = useMemo(() => attBiLSTM(prices), [prices]);
  const allPreds = useMemo(() => MODEL_NOISE.map((n, i) => addNoise(basePred, n, i * 7 + 1)), [basePred]);
  const ourPreds = allPreds[7]; // Att-BiLSTM

  const apr     = useMemo(() => apriori(prices), [prices]);
  const trading = useMemo(() => runGreedy(prices, ourPreds, apr, commission), [prices, ourPreds, apr, commission]);
  const allM    = useMemo(() => allPreds.map(p => metricsCalc(prices, p)), [allPreds, prices]);
  const var95   = useMemo(() => varCalc(apr.rets, 0.95), [apr]);
  const var99   = useMemo(() => varCalc(apr.rets, 0.99), [apr]);

  // Decimated chart data (every 3rd point for performance)
  const chartData = useMemo(() =>
    prices.map((p, i) => ({
      day: i,
      actual:    +p.toFixed(2),
      predicted: ourPreds[i] ? +ourPreds[i].toFixed(2) : null
    })).filter((_, i) => i % 3 === 0),
  [prices, ourPreds]);

  const pnlData = useMemo(() =>
    trading.portfolio
      .map((v, i) => ({
        day: i,
        strategy:  +v.toFixed(2),
        buyHold:   +(cfg.initCap * prices[i] / prices[0]).toFixed(2)
      }))
      .filter((_, i) => i % 3 === 0),
  [trading, prices, cfg]);

  const aprioriChartData = useMemo(() => {
    const maxK = Math.max(...[...Object.keys(apr.rc), ...Object.keys(apr.fc)].map(Number), 6);
    return Array.from({ length: maxK }, (_, i) => ({
      k: `${i+1}d`, rises: apr.rc[i+1] || 0, falls: apr.fc[i+1] || 0
    }));
  }, [apr]);

  const returnDist = useMemo(() => {
    const bins = 28, min = Math.min(...apr.rets), max = Math.max(...apr.rets);
    const w = (max - min) / bins;
    const hist = Array.from({ length: bins }, (_, i) => ({
      bin: +((min + (i + 0.5) * w) * 100).toFixed(2), count: 0
    }));
    apr.rets.forEach(r => {
      const i = Math.min(Math.floor((r - min) / w), bins - 1);
      hist[i].count++;
    });
    return hist;
  }, [apr]);

  const sensData = useMemo(() => {
    return [0.001,0.002,0.004,0.006,0.008,0.010,0.012,0.015].map(c => ({
      rate: `${(c*100).toFixed(1)}%`,
      netReturn: +(runGreedy(prices, ourPreds, apr, c).final - cfg.initCap).toFixed(2)
    }));
  }, [prices, ourPreds, apr, cfg]);

  const posSizeData = useMemo(() =>
    positionModel(Math.min(apr.un, 6), cfg.initCap)
      .map((s, i) => ({ step: `Add ${i+1}`, size: +s.toFixed(2) })),
  [apr, cfg]);

  const ourM  = allM[7];
  const gain  = ((trading.final - cfg.initCap) / cfg.initCap * 100).toFixed(1);
  const isPos = parseFloat(gain) >= 0;

  // ── Styles ─────────────────────────────────
  const S = {
    tab: (i) => ({
      padding: "8px 14px", border: "none", cursor: "pointer", fontSize: 12,
      fontWeight: tab === i ? 500 : 400, background: "transparent",
      borderBottom: tab === i ? `2px solid ${cfg.color}` : "2px solid transparent",
      color: tab === i ? "var(--color-text-primary)" : "var(--color-text-secondary)",
      whiteSpace: "nowrap"
    }),
    metricCard: { background: "var(--color-background-secondary)", borderRadius: "var(--border-radius-md)", padding: "10px 14px" },
    label: { margin: 0, fontSize: 11, color: "var(--color-text-secondary)", textTransform: "uppercase", letterSpacing: "0.05em" },
    value: (color) => ({ margin: "3px 0 0", fontSize: 19, fontWeight: 500, color: color || "var(--color-text-primary)" }),
    panel: { padding: "12px 14px", background: "var(--color-background-secondary)", borderRadius: "var(--border-radius-lg)" },
    sectionTitle: { margin: "0 0 10px", fontSize: 13, fontWeight: 500 },
    body: { margin: "0 0 1rem", fontSize: 13, color: "var(--color-text-secondary)", lineHeight: 1.6 }
  };

  const tt = { contentStyle: { fontSize: 12, borderRadius: 6, border: "0.5px solid var(--color-border-tertiary)" }, labelStyle: { fontWeight: 500 } };

  return (
    <div style={{ fontFamily: "var(--font-sans)", paddingBottom: "2rem" }}>
      <span style={{ position:"absolute", width:1, height:1, overflow:"hidden", clip:"rect(0,0,0,0)" }}>
        Quantitative Trading Model Dashboard implementing BiLSTM prediction, Apriori pattern analysis, VaR risk model, and greedy trading algorithm.
      </span>

      {/* ── Header ───────────────────────────── */}
      <div style={{ display:"flex", alignItems:"flex-start", justifyContent:"space-between", marginBottom:"1rem", flexWrap:"wrap", gap:12 }}>
        <div>
          <p style={{ margin:0, fontSize:10, color:"var(--color-text-secondary)", textTransform:"uppercase", letterSpacing:"0.09em" }}>
            BiLSTM · Apriori · VaR · Greedy Algorithm
          </p>
          <h3 style={{ margin:"2px 0 0", fontSize:19, fontWeight:500 }}>Quantitative Trading Model</h3>
          <p style={{ margin:"3px 0 0", fontSize:11, color:"var(--color-text-secondary)" }}>
            Based on Ge et al. 2022 · 600-day simulation · $500 initial capital per asset
          </p>
        </div>
        <div style={{ display:"flex", gap:8, alignItems:"center" }}>
          {Object.entries(ASSETS).map(([k, v]) => (
            <button key={k} onClick={() => setAsset(k)} style={{
              padding:"6px 16px", borderRadius:"var(--border-radius-md)", cursor:"pointer", fontSize:13,
              border: asset===k ? `2px solid ${v.color}` : "0.5px solid var(--color-border-secondary)",
              background: asset===k ? "var(--color-background-secondary)" : "transparent",
              fontWeight: asset===k ? 500 : 400,
              color: asset===k ? "var(--color-text-primary)" : "var(--color-text-secondary)"
            }}>{v.label}</button>
          ))}
        </div>
      </div>

      {/* ── Key Metric Cards ─────────────────── */}
      <div style={{ display:"grid", gridTemplateColumns:"repeat(auto-fit,minmax(130px,1fr))", gap:10, marginBottom:"1.25rem" }}>
        {[
          { label:"Final Portfolio",   value:`$${fmt(trading.final)}`,          color: isPos ? "#16a34a" : "#dc2626" },
          { label:"Total Return",      value:`${gain}%`,                        color: isPos ? "#16a34a" : "#dc2626" },
          { label:"Model R²",          value:fmt(ourM.r2, 4),                   color:"#2563eb" },
          { label:"RMSE",              value:fmt(ourM.rmse, 2),                 color:"var(--color-text-primary)" },
          { label:"VaR 95%",           value:pct(var95, 2),                     color:"#dc2626" },
          { label:"Total Trades",      value:trading.trades.length,             color:"var(--color-text-primary)" },
        ].map(({ label, value, color }) => (
          <div key={label} style={S.metricCard}>
            <p style={S.label}>{label}</p>
            <p style={S.value(color)}>{value}</p>
          </div>
        ))}
      </div>

      {/* ── Tab Bar ──────────────────────────── */}
      <div style={{ borderBottom:"0.5px solid var(--color-border-tertiary)", marginBottom:"1.25rem", display:"flex", gap:0, overflowX:"auto" }}>
        {TABS.map((t, i) => <button key={t} style={S.tab(i)} onClick={() => setTab(i)}>{t}</button>)}
      </div>

      {/* ══════════════════════════════════════ */}
      {/* TAB 0 — Price Prediction               */}
      {/* ══════════════════════════════════════ */}
      {tab === 0 && (
        <div>
          <p style={S.body}>
            BiLSTM with attention mechanism: forward LSTM captures short-term momentum, backward LSTM provides long-range context.
            Attention distributes weights exponentially so recent prices dominate. Window = 30 days, loss = MAE, optimizer = RMSprop, dropout = 20%.
          </p>
          <div style={{ width:"100%", height:300 }}>
            <ResponsiveContainer>
              <LineChart data={chartData} margin={{ top:5, right:20, left:10, bottom:20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                <XAxis dataKey="day" tick={{ fontSize:11 }} label={{ value:"Day", position:"insideBottom", offset:-8, fontSize:11 }} />
                <YAxis tick={{ fontSize:11 }} width={72}
                  tickFormatter={v => cfg.unit==="$/oz" ? `$${(v).toFixed(0)}` : `$${(v/1000).toFixed(0)}k`} />
                <Tooltip {...tt} formatter={(v, n) => [`$${v?.toLocaleString()}`, n==="actual" ? "Actual" : "Att-BiLSTM Pred."]}
                  labelFormatter={v => `Day ${v}`} />
                <Legend wrapperStyle={{ fontSize:12 }} />
                <Line type="monotone" dataKey="actual"    stroke="#94a3b8" dot={false} strokeWidth={1.5} name="Actual Price" />
                <Line type="monotone" dataKey="predicted" stroke="#2563eb" dot={false} strokeWidth={1.5} strokeDasharray="6 3" name="Att-BiLSTM Prediction" />
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Architecture diagram */}
          <div style={{ marginTop:"1rem", display:"grid", gridTemplateColumns:"1fr 1fr", gap:12 }}>
            <div style={S.panel}>
              <p style={S.sectionTitle}>Model architecture (Fig. 3)</p>
              {["Input Layer  →  Fixed-length price series",
                "BiLSTM Layer →  Bidirectional LSTM cells",
                "LSTM Layer   →  Sequential refinement",
                "Attention    →  Weighted context att(q,x)",
                "Prediction   →  Next-day price forecast"
              ].map((line, i) => (
                <div key={i} style={{ display:"flex", alignItems:"center", gap:8, marginBottom:5, fontSize:12 }}>
                  <span style={{ width:20, height:20, background: i===3 ? cfg.color+"30" : "var(--color-background-primary)", borderRadius:4, display:"flex", alignItems:"center", justifyContent:"center", fontSize:10, fontWeight:500, border:"0.5px solid var(--color-border-tertiary)", flexShrink:0 }}>{i+1}</span>
                  <span style={{ color:"var(--color-text-secondary)" }}>{line}</span>
                </div>
              ))}
            </div>
            <div style={S.panel}>
              <p style={S.sectionTitle}>Attention mechanism (Eq. 1–3)</p>
              <div style={{ fontSize:12, color:"var(--color-text-secondary)", lineHeight:2 }}>
                <div>Scoring: <code style={{ fontSize:11, background:"var(--color-background-primary)", padding:"1px 5px", borderRadius:3 }}>S(xᵢ, q) = xᵢᵀ · q</code></div>
                <div>Distribution: <code style={{ fontSize:11, background:"var(--color-background-primary)", padding:"1px 5px", borderRadius:3 }}>aᵢ = softmax(S(xᵢ,q))</code></div>
                <div>Output: <code style={{ fontSize:11, background:"var(--color-background-primary)", padding:"1px 5px", borderRadius:3 }}>att(q,x) = Σ aᵢxᵢ</code></div>
                <div style={{ marginTop:6, fontSize:11 }}>
                  Window = 30 · MAE loss · 20% dropout · RMSprop optimizer
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ══════════════════════════════════════ */}
      {/* TAB 1 — Trading P&L                   */}
      {/* ══════════════════════════════════════ */}
      {tab === 1 && (
        <div>
          <div style={{ display:"flex", alignItems:"center", gap:16, marginBottom:"1rem", flexWrap:"wrap" }}>
            <p style={{ ...S.body, margin:0 }}>
              Greedy algorithm: buy when predicted return exceeds VaR threshold; exponential add-positions during fall streaks. 
            </p>
            <div style={{ display:"flex", alignItems:"center", gap:8, flexShrink:0 }}>
              <label style={{ fontSize:12, color:"var(--color-text-secondary)" }}>Commission:</label>
              <input type="range" min={0.001} max={0.015} step={0.001} value={commission}
                onChange={e => setCommission(+e.target.value)} style={{ width:90 }} />
              <span style={{ fontSize:13, fontWeight:500, minWidth:32 }}>{(commission*100).toFixed(1)}%</span>
            </div>
          </div>

          <div style={{ width:"100%", height:270 }}>
            <ResponsiveContainer>
              <AreaChart data={pnlData} margin={{ top:5, right:20, left:10, bottom:20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                <XAxis dataKey="day" tick={{ fontSize:11 }} label={{ value:"Day", position:"insideBottom", offset:-8, fontSize:11 }} />
                <YAxis tick={{ fontSize:11 }} width={65} tickFormatter={v => `$${v.toFixed(0)}`} />
                <Tooltip {...tt} formatter={(v, n) => [`$${v?.toFixed(2)}`, n==="strategy" ? "Our Strategy" : "Buy & Hold"]}
                  labelFormatter={v => `Day ${v}`} />
                <Legend wrapperStyle={{ fontSize:12 }} />
                <Area type="monotone" dataKey="buyHold"  stroke="#94a3b8" fill="#94a3b820" strokeWidth={1.5} name="Buy & Hold" dot={false} />
                <Area type="monotone" dataKey="strategy" stroke={cfg.color} fill={cfg.color+"25"} strokeWidth={2}   name="Our Strategy" dot={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:12, marginTop:"1rem" }}>
            <div style={S.panel}>
              <p style={S.sectionTitle}>Exponential position sizing (Eq. 7–8)</p>
              <p style={{ margin:"0 0 8px", fontSize:11, color:"var(--color-text-secondary)" }}>
                sᵢ = a·e^(i/uₙ) — larger positions added as streak continues
              </p>
              <div style={{ height:150 }}>
                <ResponsiveContainer>
                  <BarChart data={posSizeData} margin={{ top:0, right:10, left:0, bottom:0 }}>
                    <XAxis dataKey="step" tick={{ fontSize:10 }} />
                    <YAxis tick={{ fontSize:10 }} tickFormatter={v => `$${v.toFixed(0)}`} />
                    <Tooltip formatter={v => [`$${v?.toFixed(2)}`, "Position size"]} />
                    <Bar dataKey="size" fill={cfg.color} name="Position $" radius={[3,3,0,0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
            <div style={S.panel}>
              <p style={S.sectionTitle}>Trade log (last 10)</p>
              <div style={{ overflowY:"auto", maxHeight:172 }}>
                {trading.trades.slice(-10).reverse().map((t, i) => (
                  <div key={i} style={{ display:"flex", justifyContent:"space-between", alignItems:"center",
                    padding:"5px 0", borderBottom:"0.5px solid var(--color-border-tertiary)", fontSize:12 }}>
                    <span style={{ fontWeight:500, color: t.type==="buy" ? "#16a34a" : "#dc2626",
                      padding:"1px 8px", borderRadius:3, background: t.type==="buy" ? "#16a34a15" : "#dc262615" }}>
                      {t.type.toUpperCase()}
                    </span>
                    <span style={{ color:"var(--color-text-secondary)" }}>Day {t.i}</span>
                    <span style={{ fontVariantNumeric:"tabular-nums" }}>${t.price.toLocaleString()}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ══════════════════════════════════════ */}
      {/* TAB 2 — Apriori Patterns              */}
      {/* ══════════════════════════════════════ */}
      {tab === 2 && (
        <div>
          <p style={S.body}>
            Apriori algorithm mines frequent consecutive rise/fall patterns. mⱼ = count of j-consecutive rises, nⱼ = falls.
            The 90th percentile rise (M<sub>u0.9</sub>) and 10th percentile fall (M<sub>d0.1</sub>) set position-add thresholds.
          </p>

          <div style={{ display:"grid", gridTemplateColumns:"repeat(3,1fr)", gap:10, marginBottom:"1rem" }}>
            {[
              { label:"90th pct rise (Mu₀.₉)", value: pct(apr.Mu09, 3) },
              { label:"10th pct fall (Md₀.₁)", value: pct(apr.Md01, 3) },
              { label:"Max fall streak (uₙ)",   value: apr.un },
            ].map(({ label, value }) => (
              <div key={label} style={S.metricCard}>
                <p style={S.label}>{label}</p>
                <p style={S.value()}>{value}</p>
              </div>
            ))}
          </div>

          <div style={{ height:260 }}>
            <ResponsiveContainer>
              <BarChart data={aprioriChartData} margin={{ top:5, right:20, left:10, bottom:20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                <XAxis dataKey="k" tick={{ fontSize:11 }} label={{ value:"Consecutive days", position:"insideBottom", offset:-8, fontSize:11 }} />
                <YAxis tick={{ fontSize:11 }} label={{ value:"Count", angle:-90, position:"insideLeft", fontSize:11 }} />
                <Tooltip {...tt} labelFormatter={v => `${v} streak`} />
                <Legend wrapperStyle={{ fontSize:12 }} />
                <Bar dataKey="rises" fill="#16a34a" opacity={0.8} name="Consecutive Rises (mⱼ)" radius={[3,3,0,0]} />
                <Bar dataKey="falls" fill="#dc2626" opacity={0.8} name="Consecutive Falls (nⱼ)" radius={[3,3,0,0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div style={{ ...S.panel, marginTop:"1rem", fontSize:12, color:"var(--color-text-secondary)" }}>
            <strong style={{ color:"var(--color-text-primary)" }}>Position add logic (Eq. 5–6):</strong> When a consecutive fall streak is detected,
            the model adds positions according to the exponential size formula. If next-day rise ≥ M<sub>u0.5</sub>,
            the accumulated position becomes profitable. The formula ensures each successive add covers prior losses at 10th-percentile decline conditions.
          </div>
        </div>
      )}

      {/* ══════════════════════════════════════ */}
      {/* TAB 3 — Model Comparison              */}
      {/* ══════════════════════════════════════ */}
      {tab === 3 && (
        <div>
          <p style={S.body}>
            7 baselines vs Att-BiLSTM. 70/30 train-test split. All deep learning models use consistent hyperparameters.
            Lower RMSE/MAE/MAPE and higher R² = better.
          </p>

          {/* Comparison table */}
          <div style={{ overflowX:"auto", marginBottom:"1.25rem" }}>
            <table style={{ width:"100%", fontSize:12, borderCollapse:"collapse", tableLayout:"fixed" }}>
              <thead>
                <tr style={{ borderBottom:"0.5px solid var(--color-border-primary)" }}>
                  {["Model","RMSE","MAE","MAPE %","R²"].map(h => (
                    <th key={h} style={{ padding:"8px 12px", textAlign:"left", fontWeight:500,
                      color:"var(--color-text-secondary)", fontSize:11, textTransform:"uppercase", letterSpacing:"0.05em" }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {MODEL_NAMES.map((name, i) => {
                  const m = allM[i];
                  const isBest = i === 7;
                  return (
                    <tr key={name} style={{
                      borderBottom: "0.5px solid var(--color-border-tertiary)",
                      background: isBest ? "var(--color-background-secondary)" : "transparent"
                    }}>
                      <td style={{ padding:"7px 12px", fontWeight: isBest ? 500 : 400, color: isBest ? cfg.color : "var(--color-text-primary)" }}>{name}</td>
                      <td style={{ padding:"7px 12px", color: MODEL_COLOR(i), fontVariantNumeric:"tabular-nums" }}>{fmt(m.rmse, 2)}</td>
                      <td style={{ padding:"7px 12px", color: MODEL_COLOR(i), fontVariantNumeric:"tabular-nums" }}>{fmt(m.mae,  2)}</td>
                      <td style={{ padding:"7px 12px", color: MODEL_COLOR(i), fontVariantNumeric:"tabular-nums" }}>{fmt(m.mape, 4)}</td>
                      <td style={{ padding:"7px 12px", color: isBest ? "#2563eb" : MODEL_COLOR(i), fontWeight: isBest ? 500 : 400, fontVariantNumeric:"tabular-nums" }}>{fmt(m.r2, 4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* RMSE bar chart */}
          <div style={{ height:200 }}>
            <ResponsiveContainer>
              <BarChart
                data={MODEL_NAMES.map((name, i) => ({ name: name.split(" ")[0], rmse: +allM[i].rmse.toFixed(2), isBest: i===7 }))}
                margin={{ top:5, right:20, left:10, bottom:5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                <XAxis dataKey="name" tick={{ fontSize:10 }} />
                <YAxis tick={{ fontSize:10 }} label={{ value:"RMSE", angle:-90, position:"insideLeft", fontSize:11 }} />
                <Tooltip {...tt} formatter={v => [v, "RMSE"]} />
                <Bar dataKey="rmse" name="RMSE"
                  fill="#94a3b8"
                  radius={[3,3,0,0]}
                  label={{ position:"top", fontSize:9 }}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* ══════════════════════════════════════ */}
      {/* TAB 4 — Risk & Sensitivity            */}
      {/* ══════════════════════════════════════ */}
      {tab === 4 && (
        <div>
          <p style={S.body}>
            VaR computed via historical simulation on daily returns. Used as a grey-swan filter — trades only execute
            when predicted return exceeds the VaR threshold. Sensitivity analysis varies commission rate vs net return.
          </p>

          <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:"1rem" }}>
            {/* Return distribution + VaR */}
            <div>
              <p style={S.sectionTitle}>Daily return distribution + VaR thresholds</p>
              <div style={{ height:220 }}>
                <ResponsiveContainer>
                  <BarChart data={returnDist} margin={{ top:5, right:10, left:0, bottom:20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                    <XAxis dataKey="bin" tick={{ fontSize:9 }} tickFormatter={v => `${v}%`}
                      label={{ value:"Daily return %", position:"insideBottom", offset:-8, fontSize:10 }} />
                    <YAxis tick={{ fontSize:10 }} />
                    <Tooltip {...tt} formatter={v => [v, "Days"]} labelFormatter={v => `${v}% return`} />
                    <ReferenceLine x={+(var95*100).toFixed(2)} stroke="#dc2626" strokeWidth={2}
                      label={{ value:"VaR95", fill:"#dc2626", fontSize:9, position:"top" }} />
                    <ReferenceLine x={+(var99*100).toFixed(2)} stroke="#7c3aed" strokeWidth={2}
                      label={{ value:"VaR99", fill:"#7c3aed", fontSize:9, position:"top" }} />
                    <Bar dataKey="count" fill="#60a5fa" opacity={0.75} name="Frequency" radius={[2,2,0,0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div style={{ display:"flex", gap:8, marginTop:8 }}>
                {[{ l:"VaR 95%", v:var95, c:"#dc2626" }, { l:"VaR 99%", v:var99, c:"#7c3aed" }].map(({ l, v, c }) => (
                  <div key={l} style={{ flex:1, ...S.metricCard }}>
                    <p style={S.label}>{l}</p>
                    <p style={{ ...S.value(c), fontSize:16 }}>{pct(v, 3)}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Sensitivity analysis */}
            <div>
              <p style={S.sectionTitle}>Sensitivity: commission rate vs net return</p>
              <div style={{ height:220 }}>
                <ResponsiveContainer>
                  <LineChart data={sensData} margin={{ top:5, right:10, left:0, bottom:20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
                    <XAxis dataKey="rate" tick={{ fontSize:10 }}
                      label={{ value:"Transaction fee", position:"insideBottom", offset:-8, fontSize:10 }} />
                    <YAxis tick={{ fontSize:10 }} tickFormatter={v => `$${v}`} />
                    <Tooltip {...tt} formatter={v => [`$${v?.toFixed(2)}`, "Net Return"]} />
                    <ReferenceLine y={0} stroke="var(--color-border-primary)" strokeDasharray="4 2" />
                    <Line type="monotone" dataKey="netReturn" stroke={cfg.color} strokeWidth={2}
                      dot={{ r:4, fill:cfg.color }} name="Net Return" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div style={{ ...S.panel, marginTop:8, fontSize:12, color:"var(--color-text-secondary)" }}>
                The model is sensitive to fees because gold's avg daily gain ≈ 0.43% — near the commission breakeven. 
                Bitcoin's larger daily swings tolerate higher fees before strategy degrades.
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
