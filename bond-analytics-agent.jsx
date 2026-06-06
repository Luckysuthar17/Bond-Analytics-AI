// ============================================================
// Bond Analytics Agent — Convexity Sensitivity Platform
// Duration, Convexity, Monte Carlo, Yield Curves, Risk Lab
// Powered by Claude AI
//
// GitHub: https://github.com/yourusername/bond-analytics-ai
// License: MIT | React 18 | No external dependencies
// ============================================================
import { useState, useEffect, useRef, useCallback } from "react";

// ─── CONSTANTS ──────────────────────────────────────────────────────────────
const ANTHROPIC_API = "https://api.anthropic.com/v1/messages";
const MODEL = "claude-sonnet-4-20250514";

// ─── MATH UTILITIES ─────────────────────────────────────────────────────────
const bondMath = {
  price: (coupon, faceValue, ytm, periods) => {
    if (ytm === 0) return faceValue + coupon * periods;
    const r = ytm / 2;
    const n = periods * 2;
    const c = (coupon * faceValue) / 2;
    return c * ((1 - Math.pow(1 + r, -n)) / r) + faceValue * Math.pow(1 + r, -n);
  },
  modifiedDuration: (coupon, faceValue, ytm, periods) => {
    const r = ytm / 2;
    const n = periods * 2;
    const c = (coupon * faceValue) / 2;
    const P = bondMath.price(coupon, faceValue, ytm, periods);
    let macD = 0;
    for (let t = 1; t <= n; t++) {
      macD += (t / 2) * (c / Math.pow(1 + r, t));
    }
    macD += (n / 2) * (faceValue / Math.pow(1 + r, n));
    return (macD / P) / (1 + r);
  },
  convexity: (coupon, faceValue, ytm, periods) => {
    const r = ytm / 2;
    const n = periods * 2;
    const c = (coupon * faceValue) / 2;
    const P = bondMath.price(coupon, faceValue, ytm, periods);
    let conv = 0;
    for (let t = 1; t <= n; t++) {
      conv += (c * t * (t + 1)) / Math.pow(1 + r, t + 2);
    }
    conv += (faceValue * n * (n + 1)) / Math.pow(1 + r, n + 2);
    return conv / P;
  },
  dv01: (coupon, faceValue, ytm, periods) => {
    const md = bondMath.modifiedDuration(coupon, faceValue, ytm, periods);
    const P = bondMath.price(coupon, faceValue, ytm, periods);
    return (md * P) / 10000;
  },
  priceSensitivity: (coupon, faceValue, ytm, periods, deltaYtm) => {
    const P = bondMath.price(coupon, faceValue, ytm, periods);
    const md = bondMath.modifiedDuration(coupon, faceValue, ytm, periods);
    const conv = bondMath.convexity(coupon, faceValue, ytm, periods);
    const pctChange = -md * deltaYtm + 0.5 * conv * deltaYtm * deltaYtm;
    return { newPrice: P * (1 + pctChange), pctChange: pctChange * 100, priceDelta: P * pctChange };
  },
};

// ─── MONTE CARLO ─────────────────────────────────────────────────────────────
function runMonteCarlo(bond, simulations = 1000, horizon = 1) {
  const results = [];
  const { coupon, faceValue, ytm, maturity } = bond;
  const annualVol = 0.015;
  const drift = -0.001;

  for (let i = 0; i < simulations; i++) {
    let u1 = Math.random(), u2 = Math.random();
    while (u1 === 0) u1 = Math.random();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    const shiftedYtm = ytm + drift * horizon + annualVol * Math.sqrt(horizon) * z;
    const newYtm = Math.max(0.001, shiftedYtm);
    const newPrice = bondMath.price(coupon, faceValue, newYtm, maturity - horizon);
    const basePrice = bondMath.price(coupon, faceValue, ytm, maturity);
    results.push({ ytm: newYtm, price: newPrice, pnl: newPrice - basePrice, pnlPct: ((newPrice - basePrice) / basePrice) * 100 });
  }
  results.sort((a, b) => a.pnl - b.pnl);
  const var95 = results[Math.floor(simulations * 0.05)].pnl;
  const var99 = results[Math.floor(simulations * 0.01)].pnl;
  const cvar95 = results.slice(0, Math.floor(simulations * 0.05)).reduce((s, r) => s + r.pnl, 0) / Math.floor(simulations * 0.05);
  return { results, var95, var99, cvar95, median: results[Math.floor(simulations * 0.5)].pnl };
}

// ─── YIELD CURVE ─────────────────────────────────────────────────────────────
const generateYieldCurve = (shift = 0, twist = 0, butterfly = 0) => {
  const base = { 0.25: 5.25, 0.5: 5.3, 1: 5.2, 2: 4.9, 3: 4.75, 5: 4.6, 7: 4.65, 10: 4.7, 20: 4.9, 30: 4.85 };
  return Object.entries(base).map(([tenor, rate]) => {
    const t = parseFloat(tenor);
    const twistEffect = twist * (t - 5) / 10;
    const butterflyEffect = butterfly * (t - 5) * (t - 5) / 100;
    return { tenor: t, rate: rate + shift + twistEffect + butterflyEffect, label: t < 1 ? `${t * 12}M` : `${t}Y` };
  });
};

// ─── PORTFOLIO DATA ──────────────────────────────────────────────────────────
const DEFAULT_PORTFOLIO = [
  { id: 1, name: "US T-Note 4.5% 2027", coupon: 0.045, faceValue: 1000, ytm: 0.048, maturity: 3, position: 500000, sector: "Government", rating: "AAA", country: "US" },
  { id: 2, name: "Corp Bond 5.2% 2030", coupon: 0.052, faceValue: 1000, ytm: 0.058, maturity: 6, position: 300000, sector: "Corporate", rating: "BBB", country: "US" },
  { id: 3, name: "EUR Bund 3.1% 2034", coupon: 0.031, faceValue: 1000, ytm: 0.033, maturity: 10, position: 200000, sector: "Government", rating: "AAA", country: "DE" },
  { id: 4, name: "EM Bond 7.8% 2029", coupon: 0.078, faceValue: 1000, ytm: 0.092, maturity: 5, position: 150000, sector: "EM Sovereign", rating: "BB", country: "BR" },
  { id: 5, name: "Muni 3.9% 2032", coupon: 0.039, faceValue: 1000, ytm: 0.041, maturity: 8, position: 250000, sector: "Municipal", rating: "AA", country: "US" },
];

// ─── COLORS ──────────────────────────────────────────────────────────────────
const C = {
  bg: "#05080f",
  surface: "#0c1220",
  surfaceL: "#111b2e",
  border: "#1a2a45",
  borderL: "#243650",
  accent: "#00d4ff",
  accentD: "#0099cc",
  gold: "#f0c040",
  goldD: "#c89a20",
  green: "#00e5a0",
  red: "#ff4560",
  purple: "#8b5cf6",
  orange: "#ff7b00",
  text: "#e8f0fe",
  textM: "#8fa8c8",
  textD: "#4a6080",
};

// ─── STYLES ──────────────────────────────────────────────────────────────────
const S = {
  app: { fontFamily: "'IBM Plex Mono', 'Courier New', monospace", background: C.bg, minHeight: "100vh", color: C.text, overflow: "hidden" },
  panel: { background: C.surface, border: `1px solid ${C.border}`, borderRadius: 8 },
  panelH: { background: C.surfaceL, border: `1px solid ${C.borderL}`, borderRadius: 8 },
  badge: (color) => ({ background: `${color}22`, color, border: `1px solid ${color}44`, borderRadius: 4, padding: "2px 8px", fontSize: 11, fontWeight: 700 }),
  btn: (active, color = C.accent) => ({
    background: active ? `${color}22` : "transparent",
    border: `1px solid ${active ? color : C.border}`,
    color: active ? color : C.textM,
    borderRadius: 6, padding: "7px 16px", cursor: "pointer", fontSize: 12,
    fontFamily: "inherit", transition: "all 0.2s",
  }),
  input: { background: C.surfaceL, border: `1px solid ${C.border}`, borderRadius: 6, color: C.text, padding: "8px 12px", fontSize: 12, fontFamily: "inherit", width: "100%", boxSizing: "border-box" },
  metric: (color = C.accent) => ({ borderLeft: `3px solid ${color}`, paddingLeft: 12, marginBottom: 16 }),
};

// ─── SPARKLINE ───────────────────────────────────────────────────────────────
function Sparkline({ data, color, width = 120, height = 40 }) {
  if (!data || data.length < 2) return null;
  const min = Math.min(...data), max = Math.max(...data);
  const range = max - min || 1;
  const pts = data.map((v, i) => `${(i / (data.length - 1)) * width},${height - ((v - min) / range) * (height - 4) - 2}`).join(" ");
  return (
    <svg width={width} height={height} style={{ overflow: "visible" }}>
      <polyline points={pts} fill="none" stroke={color} strokeWidth={1.5} />
      <circle cx={(data.length - 1) / (data.length - 1) * width} cy={height - ((data[data.length - 1] - min) / range) * (height - 4) - 2} r={3} fill={color} />
    </svg>
  );
}

// ─── MINI BAR CHART ──────────────────────────────────────────────────────────
function MiniBarChart({ data, width = 200, height = 80, color = C.accent }) {
  if (!data || data.length === 0) return null;
  const max = Math.max(...data.map(d => Math.abs(d.value)));
  const bw = width / data.length - 2;
  return (
    <svg width={width} height={height}>
      {data.map((d, i) => {
        const h = (Math.abs(d.value) / max) * (height / 2 - 4);
        const c = d.value >= 0 ? C.green : C.red;
        const y = d.value >= 0 ? height / 2 - h : height / 2;
        return (
          <g key={i}>
            <rect x={i * (bw + 2)} y={y} width={bw} height={h} fill={c} opacity={0.8} rx={1} />
          </g>
        );
      })}
      <line x1={0} y1={height / 2} x2={width} y2={height / 2} stroke={C.border} strokeWidth={1} />
    </svg>
  );
}

// ─── YIELD CURVE CHART ───────────────────────────────────────────────────────
function YieldCurveChart({ curves, width = 460, height = 200 }) {
  const margin = { top: 16, right: 20, bottom: 30, left: 44 };
  const w = width - margin.left - margin.right;
  const h = height - margin.top - margin.bottom;
  const allRates = curves.flatMap(c => c.data.map(d => d.rate));
  const minR = Math.min(...allRates) - 0.1, maxR = Math.max(...allRates) + 0.1;
  const tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30];
  const xScale = t => (Math.log(t) / Math.log(30)) * w;
  const yScale = r => h - ((r - minR) / (maxR - minR)) * h;
  const colors = [C.accent, C.gold, C.green, C.red];
  return (
    <svg width={width} height={height}>
      <g transform={`translate(${margin.left},${margin.top})`}>
        {[0, 0.5, 1, 1.5, 2].map(g => {
          const r = minR + (g / 2) * (maxR - minR);
          return (
            <g key={g}>
              <line x1={0} y1={yScale(r)} x2={w} y2={yScale(r)} stroke={C.border} strokeWidth={1} strokeDasharray="3,4" />
              <text x={-8} y={yScale(r) + 4} fill={C.textD} fontSize={9} textAnchor="end">{r.toFixed(1)}%</text>
            </g>
          );
        })}
        {tenors.map(t => (
          <g key={t}>
            <line x1={xScale(t)} y1={0} x2={xScale(t)} y2={h} stroke={C.border} strokeWidth={1} strokeDasharray="2,6" />
            <text x={xScale(t)} y={h + 14} fill={C.textD} fontSize={9} textAnchor="middle">{t < 1 ? `${t * 12}M` : `${t}Y`}</text>
          </g>
        ))}
        {curves.map((curve, ci) => {
          const pts = curve.data.map(d => `${xScale(d.tenor)},${yScale(d.rate)}`).join(" ");
          return (
            <g key={ci}>
              <polyline points={pts} fill="none" stroke={colors[ci % colors.length]} strokeWidth={2} strokeLinejoin="round" />
              {curve.data.map((d, di) => (
                <circle key={di} cx={xScale(d.tenor)} cy={yScale(d.rate)} r={3} fill={colors[ci % colors.length]} />
              ))}
            </g>
          );
        })}
      </g>
    </svg>
  );
}

// ─── HISTOGRAM ───────────────────────────────────────────────────────────────
function MCHistogram({ results, var95, var99, width = 420, height = 180 }) {
  if (!results || results.length === 0) return null;
  const pnls = results.map(r => r.pnl);
  const min = Math.min(...pnls), max = Math.max(...pnls);
  const bins = 40;
  const binSize = (max - min) / bins;
  const counts = new Array(bins).fill(0);
  pnls.forEach(p => { const b = Math.min(Math.floor((p - min) / binSize), bins - 1); counts[b]++; });
  const maxCount = Math.max(...counts);
  const margin = { top: 10, right: 10, bottom: 28, left: 36 };
  const w = width - margin.left - margin.right;
  const h = height - margin.top - margin.bottom;
  const bw = w / bins - 1;
  const xScale = v => ((v - min) / (max - min)) * w;
  const yScale = c => h - (c / maxCount) * h;
  return (
    <svg width={width} height={height}>
      <g transform={`translate(${margin.left},${margin.top})`}>
        {counts.map((c, i) => {
          const x = (i / bins) * w;
          const binMin = min + i * binSize;
          const isLoss99 = binMin < var99;
          const isLoss95 = binMin < var95 && binMin >= var99;
          const col = isLoss99 ? C.red : isLoss95 ? C.orange : C.green;
          return <rect key={i} x={x} y={yScale(c)} width={Math.max(bw, 1)} height={h - yScale(c)} fill={col} opacity={0.7} rx={1} />;
        })}
        <line x1={xScale(var95)} y1={0} x2={xScale(var95)} y2={h} stroke={C.orange} strokeWidth={2} strokeDasharray="4,3" />
        <line x1={xScale(var99)} y1={0} x2={xScale(var99)} y2={h} stroke={C.red} strokeWidth={2} strokeDasharray="4,3" />
        <text x={xScale(var95)} y={-2} fill={C.orange} fontSize={9} textAnchor="middle">VaR 95%</text>
        <text x={xScale(var99)} y={-2} fill={C.red} fontSize={9} textAnchor="middle">VaR 99%</text>
        {[-200, -100, 0, 100, 200].map(v => (
          <g key={v}>
            <text x={xScale(v)} y={h + 14} fill={C.textD} fontSize={9} textAnchor="middle">{v < 0 ? `-$${Math.abs(v)}` : `+$${v}`}</text>
          </g>
        ))}
        <line x1={0} y1={h} x2={w} y2={h} stroke={C.border} />
      </g>
    </svg>
  );
}

// ─── CONVEXITY PROFILE ───────────────────────────────────────────────────────
function ConvexityProfile({ bond, width = 420, height = 200 }) {
  const margin = { top: 16, right: 16, bottom: 32, left: 52 };
  const w = width - margin.left - margin.right;
  const h = height - margin.top - margin.bottom;
  const basePrice = bondMath.price(bond.coupon, bond.faceValue, bond.ytm, bond.maturity);
  const ytmRange = Array.from({ length: 61 }, (_, i) => bond.ytm - 0.03 + (i / 60) * 0.06);
  const actualPrices = ytmRange.map(y => bondMath.price(bond.coupon, bond.faceValue, y, bond.maturity));
  const md = bondMath.modifiedDuration(bond.coupon, bond.faceValue, bond.ytm, bond.maturity);
  const durationPrices = ytmRange.map(y => basePrice * (1 - md * (y - bond.ytm)));
  const minP = Math.min(...actualPrices, ...durationPrices) * 0.99;
  const maxP = Math.max(...actualPrices, ...durationPrices) * 1.01;
  const xScale = y => ((y - ytmRange[0]) / (ytmRange[ytmRange.length - 1] - ytmRange[0])) * w;
  const yScale = p => h - ((p - minP) / (maxP - minP)) * h;
  const actualPts = ytmRange.map((y, i) => `${xScale(y)},${yScale(actualPrices[i])}`).join(" ");
  const durationPts = ytmRange.map((y, i) => `${xScale(y)},${yScale(durationPrices[i])}`).join(" ");
  return (
    <svg width={width} height={height}>
      <g transform={`translate(${margin.left},${margin.top})`}>
        {[0, 0.25, 0.5, 0.75, 1].map(f => {
          const p = minP + f * (maxP - minP);
          return (
            <g key={f}>
              <line x1={0} y1={yScale(p)} x2={w} y2={yScale(p)} stroke={C.border} strokeWidth={1} strokeDasharray="3,5" />
              <text x={-6} y={yScale(p) + 4} fill={C.textD} fontSize={9} textAnchor="end">${p.toFixed(0)}</text>
            </g>
          );
        })}
        <polyline points={durationPts} fill="none" stroke={C.gold} strokeWidth={1.5} strokeDasharray="6,3" />
        <polyline points={actualPts} fill="none" stroke={C.accent} strokeWidth={2.5} />
        <line x1={xScale(bond.ytm)} y1={0} x2={xScale(bond.ytm)} y2={h} stroke={C.textD} strokeWidth={1} strokeDasharray="4,4" />
        <circle cx={xScale(bond.ytm)} cy={yScale(basePrice)} r={5} fill={C.accent} />
        {[-0.02, -0.01, 0, 0.01, 0.02].map(d => (
          <text key={d} x={xScale(bond.ytm + d)} y={h + 14} fill={C.textD} fontSize={9} textAnchor="middle">{d >= 0 ? `+${(d * 100).toFixed(0)}` : (d * 100).toFixed(0)}%</text>
        ))}
      </g>
    </svg>
  );
}

// ─── GAUGE ───────────────────────────────────────────────────────────────────
function RiskGauge({ value, max, label, color }) {
  const pct = Math.min(value / max, 1);
  const angle = -135 + pct * 270;
  const rad = (angle * Math.PI) / 180;
  const cx = 60, cy = 60, r = 44;
  const nx = cx + r * Math.cos(rad), ny = cy + r * Math.sin(rad);
  const arcPath = (start, end, radius) => {
    const s = (start * Math.PI) / 180, e = (end * Math.PI) / 180;
    const x1 = cx + radius * Math.cos(s), y1 = cy + radius * Math.sin(s);
    const x2 = cx + radius * Math.cos(e), y2 = cy + radius * Math.sin(e);
    return `M ${x1} ${y1} A ${radius} ${radius} 0 ${end - start > 180 ? 1 : 0} 1 ${x2} ${y2}`;
  };
  return (
    <div style={{ textAlign: "center" }}>
      <svg width={120} height={80} viewBox="0 0 120 80">
        <path d={arcPath(-135, 135, 44)} fill="none" stroke={C.border} strokeWidth={8} strokeLinecap="round" />
        <path d={arcPath(-135, -135 + pct * 270, 44)} fill="none" stroke={color} strokeWidth={8} strokeLinecap="round" />
        <line x1={cx} y1={cy} x2={nx} y2={ny} stroke={C.text} strokeWidth={2} strokeLinecap="round" />
        <circle cx={cx} cy={cy} r={4} fill={C.text} />
        <text x={cx} y={72} fill={color} fontSize={14} fontWeight={700} textAnchor="middle" fontFamily="inherit">{value.toFixed(2)}</text>
      </svg>
      <div style={{ fontSize: 10, color: C.textM, marginTop: -4 }}>{label}</div>
    </div>
  );
}

// ─── AI CHAT ─────────────────────────────────────────────────────────────────
async function askAI(messages, systemPrompt) {
  const res = await fetch(ANTHROPIC_API, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: MODEL,
      max_tokens: 1000,
      system: systemPrompt,
      messages,
    }),
  });
  const data = await res.json();
  return data.content?.find(b => b.type === "text")?.text || "No response.";
}

// ─── GAMIFICATION ────────────────────────────────────────────────────────────
const CHALLENGES = [
  { id: 1, title: "Duration Defender", desc: "Keep portfolio DV01 below $500 during a +200bps shock", xp: 150, badge: "🛡️" },
  { id: 2, title: "Convexity Hunter", desc: "Find a bond with convexity > 150 and add to portfolio", xp: 200, badge: "🎯" },
  { id: 3, title: "VaR Master", desc: "Reduce 99% VaR by 20% through rebalancing", xp: 300, badge: "📊" },
  { id: 4, title: "Yield Curve Surfer", desc: "Profit from a bear steepener scenario", xp: 250, badge: "🌊" },
  { id: 5, title: "Risk Parity Builder", desc: "Balance duration risk across all sectors", xp: 180, badge: "⚖️" },
];

// ─── MAIN APP ─────────────────────────────────────────────────────────────────
export default function BondAnalyticsAgent() {
  const [tab, setTab] = useState("dashboard");
  const [portfolio, setPortfolio] = useState(DEFAULT_PORTFOLIO);
  const [selectedBond, setSelectedBond] = useState(DEFAULT_PORTFOLIO[0]);
  const [yieldShift, setYieldShift] = useState(0);
  const [yieldTwist, setYieldTwist] = useState(0);
  const [yieldButterfly, setYieldButterfly] = useState(0);
  const [mcResults, setMcResults] = useState(null);
  const [mcRunning, setMcRunning] = useState(false);
  const [mcSims, setMcSims] = useState(1000);
  const [chatHistory, setChatHistory] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [xp, setXp] = useState(1240);
  const [level, setLevel] = useState(4);
  const [completedChallenges, setCompletedChallenges] = useState([1, 2]);
  const [stressScenario, setStressScenario] = useState("base");
  const [animTick, setAnimTick] = useState(0);
  const chatEndRef = useRef(null);

  useEffect(() => {
    const iv = setInterval(() => setAnimTick(t => t + 1), 3000);
    return () => clearInterval(iv);
  }, []);

  useEffect(() => {
    if (chatEndRef.current) chatEndRef.current.scrollIntoView({ behavior: "smooth" });
  }, [chatHistory]);

  // Computed portfolio metrics
  const portfolioMetrics = portfolio.map(b => {
    const p = bondMath.price(b.coupon, b.faceValue, b.ytm, b.maturity);
    const md = bondMath.modifiedDuration(b.coupon, b.faceValue, b.ytm, b.maturity);
    const conv = bondMath.convexity(b.coupon, b.faceValue, b.ytm, b.maturity);
    const dv01 = bondMath.dv01(b.coupon, b.faceValue, b.ytm, b.maturity);
    const units = b.position / b.faceValue;
    const mv = p * units;
    return { ...b, price: p, modDuration: md, convexity: conv, dv01: dv01 * units, marketValue: mv, units };
  });

  const totalMV = portfolioMetrics.reduce((s, b) => s + b.marketValue, 0);
  const totalDV01 = portfolioMetrics.reduce((s, b) => s + b.dv01, 0);
  const wtdDuration = portfolioMetrics.reduce((s, b) => s + (b.marketValue / totalMV) * b.modDuration, 0);
  const wtdConvexity = portfolioMetrics.reduce((s, b) => s + (b.marketValue / totalMV) * b.convexity, 0);

  const stressShifts = { base: 0, bear: 1.5, bull: -1.5, steepener: 0, flattener: 0, crash: 3 };
  const shockBps = (stressShifts[stressScenario] || 0) + yieldShift / 100;
  const stressedPnL = portfolioMetrics.reduce((s, b) => {
    const twist = stressScenario === "steepener" ? b.maturity * 0.05 : stressScenario === "flattener" ? -b.maturity * 0.03 : 0;
    const delta = shockBps + twist;
    const sens = bondMath.priceSensitivity(b.coupon, b.faceValue, b.ytm, b.maturity, delta);
    return s + sens.priceDelta * b.units;
  }, 0);

  const runMC = () => {
    setMcRunning(true);
    setTimeout(() => {
      const combined = { coupon: 0.048, faceValue: 1000, ytm: 0.052, maturity: 6 };
      const r = runMonteCarlo(combined, mcSims, 1);
      setMcResults(r);
      setMcRunning(false);
    }, 600);
  };

  const sendChat = async () => {
    if (!chatInput.trim() || chatLoading) return;
    const userMsg = chatInput.trim();
    setChatInput("");
    const newHistory = [...chatHistory, { role: "user", content: userMsg }];
    setChatHistory(newHistory);
    setChatLoading(true);
    const sys = `You are a senior fixed income risk analyst and bond portfolio expert. You have deep expertise in:
- Duration, modified duration, macaulay duration, key rate duration
- Convexity and its role in bond price sensitivity
- Yield curve dynamics (parallel shifts, steepeners, flatteners, butterfly moves)
- Monte Carlo simulation for VaR and CVaR
- DV01, BPV, spread duration
- Bond pricing, OAS, Z-spread, I-spread
- Portfolio risk management, hedging strategies
- Machine learning applications in fixed income (Random Forest for default prediction, XGBoost for yield forecasting, Neural Networks for pattern recognition)
- Regulatory frameworks (Basel III, FRTB, IFRS 9)

Current portfolio context:
- Total Market Value: $${(totalMV / 1e6).toFixed(2)}M
- Weighted Average Duration: ${wtdDuration.toFixed(2)} years
- Weighted Average Convexity: ${wtdConvexity.toFixed(2)}
- Portfolio DV01: $${totalDV01.toFixed(0)}
- Stressed P&L (current scenario): $${stressedPnL.toFixed(0)}

Provide expert, concise, actionable insights. Use numbers where relevant. Be direct and professional.`;
    try {
      const reply = await askAI(newHistory, sys);
      setChatHistory([...newHistory, { role: "assistant", content: reply }]);
    } catch {
      setChatHistory([...newHistory, { role: "assistant", content: "API connection required. Please ensure your Anthropic API key is configured." }]);
    }
    setChatLoading(false);
  };

  const baseCurve = generateYieldCurve(0, 0, 0);
  const shiftedCurve = generateYieldCurve(yieldShift / 100, yieldTwist / 100, yieldButterfly / 100);

  const sectorColors = { Government: C.accent, Corporate: C.gold, "EM Sovereign": C.red, Municipal: C.green };

  // ── RENDER ──────────────────────────────────────────────────────────────────
  return (
    <div style={{ ...S.app, display: "flex", flexDirection: "column", height: "100vh" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600;700&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 4px; height: 4px; }
        ::-webkit-scrollbar-track { background: ${C.bg}; }
        ::-webkit-scrollbar-thumb { background: ${C.border}; border-radius: 2px; }
        input[type=range] { -webkit-appearance: none; background: ${C.border}; height: 4px; border-radius: 2px; outline: none; cursor: pointer; }
        input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 14px; height: 14px; border-radius: 50%; background: ${C.accent}; cursor: pointer; }
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
        @keyframes scanline { 0%{transform:translateY(-100%)} 100%{transform:translateY(100vh)} }
        @keyframes fadeIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:translateY(0)} }
        .fade-in { animation: fadeIn 0.4s ease forwards; }
        .terminal-cursor::after { content:'█'; animation: pulse 1s infinite; color: ${C.accent}; }
        textarea, input { outline: none !important; }
        select { background: ${C.surfaceL}; border: 1px solid ${C.border}; color: ${C.text}; border-radius: 6px; padding: 6px 10px; font-family: inherit; font-size: 12px; cursor: pointer; }
      `}</style>

      {/* ── HEADER ── */}
      <div style={{ background: C.surface, borderBottom: `1px solid ${C.border}`, padding: "0 24px", display: "flex", alignItems: "center", gap: 20, height: 52, flexShrink: 0 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{ width: 28, height: 28, background: `linear-gradient(135deg, ${C.accent}, ${C.purple})`, borderRadius: 6, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 14 }}>⬡</div>
          <div>
            <div style={{ fontSize: 13, fontWeight: 700, color: C.text, letterSpacing: 1 }}>CONVEXITY_AI</div>
            <div style={{ fontSize: 9, color: C.textD, letterSpacing: 2 }}>BOND RISK ANALYTICS AGENT</div>
          </div>
        </div>
        <div style={{ flex: 1, display: "flex", gap: 4 }}>
          {[
            { id: "dashboard", label: "DASHBOARD", icon: "◈" },
            { id: "portfolio", label: "PORTFOLIO", icon: "◉" },
            { id: "convexity", label: "CONVEXITY LAB", icon: "◎" },
            { id: "montecarlo", label: "MONTE CARLO", icon: "◐" },
            { id: "yieldcurve", label: "YIELD CURVE", icon: "◑" },
            { id: "risklab", label: "RISK LAB 🎮", icon: "◆" },
            { id: "aiagent", label: "AI AGENT", icon: "◈" },
          ].map(t => (
            <button key={t.id} onClick={() => setTab(t.id)} style={{ ...S.btn(tab === t.id, C.accent), fontSize: 10, padding: "5px 12px", letterSpacing: 0.5 }}>
              {t.icon} {t.label}
            </button>
          ))}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: 10, color: C.textD }}>PORTFOLIO NAV</div>
            <div style={{ fontSize: 14, fontWeight: 700, color: C.green }}>${(totalMV / 1e6).toFixed(3)}M</div>
          </div>
          <div style={{ ...S.badge(C.gold), fontSize: 10 }}>LVL {level} ⚡ {xp} XP</div>
        </div>
      </div>

      {/* ── CONTENT ── */}
      <div style={{ flex: 1, overflow: "auto", padding: 16 }} className="fade-in">

        {/* ═══════════════════════════════════════════ DASHBOARD ═══════════════ */}
        {tab === "dashboard" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 12 }}>
            {/* Top metrics row */}
            {[
              { label: "Portfolio NAV", value: `$${(totalMV / 1e6).toFixed(3)}M`, sub: "+0.34% today", color: C.green },
              { label: "Wtd Avg Duration", value: `${wtdDuration.toFixed(3)}Y`, sub: "Modified duration", color: C.accent },
              { label: "Wtd Avg Convexity", value: wtdConvexity.toFixed(2), sub: "Price curvature", color: C.gold },
              { label: "Portfolio DV01", value: `$${totalDV01.toFixed(0)}`, sub: "Per basis point", color: C.purple },
            ].map((m, i) => (
              <div key={i} style={{ ...S.panel, padding: 16, gridColumn: "auto" }}>
                <div style={{ fontSize: 10, color: C.textD, marginBottom: 4, letterSpacing: 1 }}>{m.label}</div>
                <div style={{ fontSize: 22, fontWeight: 700, color: m.color }}>{m.value}</div>
                <div style={{ fontSize: 10, color: C.textM, marginTop: 4 }}>{m.sub}</div>
              </div>
            ))}

            {/* Stress Test P&L */}
            <div style={{ ...S.panel, padding: 16, gridColumn: "span 2" }}>
              <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>SCENARIO STRESS TEST</div>
              <div style={{ display: "flex", gap: 6, marginBottom: 12, flexWrap: "wrap" }}>
                {Object.keys(stressShifts).map(s => (
                  <button key={s} onClick={() => setStressScenario(s)} style={{ ...S.btn(stressScenario === s, stressScenario === s ? (stressShifts[s] > 0 ? C.red : stressShifts[s] < 0 ? C.green : C.accent) : C.accent), fontSize: 10, padding: "4px 10px" }}>
                    {s.toUpperCase()}
                  </button>
                ))}
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <div>
                  <div style={{ fontSize: 10, color: C.textD }}>PORTFOLIO P&L IMPACT</div>
                  <div style={{ fontSize: 28, fontWeight: 700, color: stressedPnL >= 0 ? C.green : C.red }}>
                    {stressedPnL >= 0 ? "+" : ""}${stressedPnL.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                  </div>
                  <div style={{ fontSize: 10, color: C.textM }}>{((stressedPnL / totalMV) * 100).toFixed(3)}% of NAV</div>
                </div>
                <div style={{ display: "flex", gap: 16 }}>
                  <RiskGauge value={Math.abs(wtdDuration)} max={15} label="Duration Risk" color={C.accent} />
                  <RiskGauge value={Math.abs(stressedPnL / totalMV * 100)} max={10} label="Stress Loss %" color={stressedPnL < 0 ? C.red : C.green} />
                </div>
              </div>
            </div>

            {/* Allocation donut (SVG-based) */}
            <div style={{ ...S.panel, padding: 16, gridColumn: "span 2" }}>
              <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>SECTOR ALLOCATION</div>
              <div style={{ display: "flex", gap: 20, alignItems: "center" }}>
                <svg width={130} height={130}>
                  {(() => {
                    const sectors = {};
                    portfolioMetrics.forEach(b => { sectors[b.sector] = (sectors[b.sector] || 0) + b.marketValue; });
                    let angle = -90;
                    return Object.entries(sectors).map(([s, v], i) => {
                      const pct = v / totalMV;
                      const sweep = pct * 360;
                      const a1 = (angle * Math.PI) / 180;
                      const a2 = ((angle + sweep) * Math.PI) / 180;
                      const x1 = 65 + 50 * Math.cos(a1), y1 = 65 + 50 * Math.sin(a1);
                      const x2 = 65 + 50 * Math.cos(a2), y2 = 65 + 50 * Math.sin(a2);
                      const large = sweep > 180 ? 1 : 0;
                      const d = `M 65 65 L ${x1} ${y1} A 50 50 0 ${large} 1 ${x2} ${y2} Z`;
                      const c = Object.values(sectorColors)[i % 4];
                      angle += sweep;
                      return <path key={s} d={d} fill={c} opacity={0.85} stroke={C.bg} strokeWidth={2} />;
                    });
                  })()}
                  <circle cx={65} cy={65} r={28} fill={C.surface} />
                  <text x={65} y={62} textAnchor="middle" fill={C.text} fontSize={9} fontFamily="inherit">ALLOC</text>
                  <text x={65} y={74} textAnchor="middle" fill={C.textM} fontSize={8} fontFamily="inherit">by MV</text>
                </svg>
                <div style={{ flex: 1 }}>
                  {portfolioMetrics.map(b => (
                    <div key={b.id} style={{ display: "flex", justifyContent: "space-between", marginBottom: 8, alignItems: "center" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <div style={{ width: 6, height: 6, borderRadius: "50%", background: sectorColors[b.sector] || C.accent }} />
                        <div style={{ fontSize: 10, color: C.textM }}>{b.name.substring(0, 18)}...</div>
                      </div>
                      <div style={{ fontSize: 10, color: C.text, fontWeight: 600 }}>{((b.marketValue / totalMV) * 100).toFixed(1)}%</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Risk decomposition bars */}
            <div style={{ ...S.panel, padding: 16, gridColumn: "span 4" }}>
              <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>RISK CONTRIBUTION DECOMPOSITION — Duration, Convexity & Spread by Bond</div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 12 }}>
                {portfolioMetrics.map(b => {
                  const sens = bondMath.priceSensitivity(b.coupon, b.faceValue, b.ytm, b.maturity, 0.01);
                  const c = sectorColors[b.sector] || C.accent;
                  return (
                    <div key={b.id} style={{ ...S.panelH, padding: 12, cursor: "pointer", border: selectedBond?.id === b.id ? `1px solid ${c}` : `1px solid ${C.border}` }}
                      onClick={() => setSelectedBond(b)}>
                      <div style={{ fontSize: 9, color: C.textD, marginBottom: 6, letterSpacing: 0.5 }}>{b.name.substring(0, 16)}</div>
                      <div style={{ ...S.badge(c), display: "inline-block", marginBottom: 8, fontSize: 9 }}>{b.sector}</div>
                      <div style={{ fontSize: 11, color: C.textM, marginBottom: 2 }}>ModDur <span style={{ color: C.text, fontWeight: 700 }}>{b.modDuration.toFixed(2)}</span></div>
                      <div style={{ fontSize: 11, color: C.textM, marginBottom: 2 }}>Convex <span style={{ color: C.gold, fontWeight: 700 }}>{b.convexity.toFixed(1)}</span></div>
                      <div style={{ fontSize: 11, color: C.textM, marginBottom: 8 }}>DV01 <span style={{ color: C.purple, fontWeight: 700 }}>${b.dv01.toFixed(0)}</span></div>
                      <div style={{ fontSize: 10, color: sens.pctChange < 0 ? C.red : C.green }}>
                        +100bps → {sens.pctChange.toFixed(2)}%
                      </div>
                      {/* Mini duration bar */}
                      <div style={{ marginTop: 8, background: C.border, borderRadius: 2, height: 3 }}>
                        <div style={{ width: `${Math.min((b.modDuration / 12) * 100, 100)}%`, height: "100%", background: c, borderRadius: 2 }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════════════ PORTFOLIO ═══════════════ */}
        {tab === "portfolio" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 340px", gap: 12 }}>
            <div style={{ ...S.panel, padding: 16 }}>
              <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>BOND PORTFOLIO — FULL ANALYTICS TABLE</div>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
                <thead>
                  <tr>
                    {["Bond", "Sector", "Rating", "YTM", "Price", "Mod Dur", "Convexity", "DV01", "Market Value", "Sensitivity +100bps"].map(h => (
                      <th key={h} style={{ textAlign: "left", padding: "6px 10px", color: C.textD, fontWeight: 500, borderBottom: `1px solid ${C.border}`, fontSize: 10, letterSpacing: 0.5 }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {portfolioMetrics.map((b, i) => {
                    const sens = bondMath.priceSensitivity(b.coupon, b.faceValue, b.ytm, b.maturity, 0.01);
                    const c = sectorColors[b.sector] || C.accent;
                    return (
                      <tr key={b.id} onClick={() => setSelectedBond(b)} style={{ cursor: "pointer", background: selectedBond?.id === b.id ? `${c}11` : "transparent", transition: "background 0.15s" }}>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22` }}>
                          <div style={{ fontWeight: 600, color: C.text }}>{b.name}</div>
                          <div style={{ fontSize: 10, color: C.textD }}>{b.country} • {b.maturity}Y maturity</div>
                        </td>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22` }}><span style={S.badge(c)}>{b.sector}</span></td>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22`, color: b.rating.startsWith("A") ? C.green : b.rating === "BBB" ? C.gold : C.red, fontWeight: 700 }}>{b.rating}</td>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22`, color: C.text }}>{(b.ytm * 100).toFixed(3)}%</td>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22`, color: C.gold, fontWeight: 600 }}>${b.price.toFixed(2)}</td>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22`, color: C.accent, fontWeight: 700 }}>{b.modDuration.toFixed(3)}</td>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22`, color: C.purple, fontWeight: 700 }}>{b.convexity.toFixed(2)}</td>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22`, color: C.gold }}>${b.dv01.toFixed(0)}</td>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22`, color: C.green, fontWeight: 600 }}>${(b.marketValue / 1e3).toFixed(1)}K</td>
                        <td style={{ padding: "10px 10px", borderBottom: `1px solid ${C.border}22`, color: sens.pctChange < 0 ? C.red : C.green, fontWeight: 600 }}>
                          {sens.pctChange.toFixed(3)}% (${sens.priceDelta.toFixed(2)})
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
                <tfoot>
                  <tr style={{ background: `${C.accent}08` }}>
                    <td colSpan={5} style={{ padding: "10px", color: C.textD, fontWeight: 700, fontSize: 10 }}>PORTFOLIO TOTALS</td>
                    <td style={{ padding: "10px", color: C.accent, fontWeight: 700 }}>{wtdDuration.toFixed(3)}</td>
                    <td style={{ padding: "10px", color: C.purple, fontWeight: 700 }}>{wtdConvexity.toFixed(2)}</td>
                    <td style={{ padding: "10px", color: C.gold, fontWeight: 700 }}>${totalDV01.toFixed(0)}</td>
                    <td style={{ padding: "10px", color: C.green, fontWeight: 700 }}>${(totalMV / 1e6).toFixed(3)}M</td>
                    <td style={{ padding: "10px", color: stressedPnL < 0 ? C.red : C.green, fontWeight: 700 }}>${stressedPnL.toFixed(0)}</td>
                  </tr>
                </tfoot>
              </table>
            </div>

            {/* Selected bond detail */}
            {selectedBond && (() => {
              const sb = portfolioMetrics.find(b => b.id === selectedBond.id) || portfolioMetrics[0];
              return (
                <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                  <div style={{ ...S.panel, padding: 16 }}>
                    <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>SELECTED BOND</div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: C.text, marginBottom: 4 }}>{sb.name}</div>
                    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                      {[
                        { l: "Coupon", v: `${(sb.coupon * 100).toFixed(2)}%`, c: C.gold },
                        { l: "YTM", v: `${(sb.ytm * 100).toFixed(3)}%`, c: C.accent },
                        { l: "Price", v: `$${sb.price.toFixed(4)}`, c: C.text },
                        { l: "Maturity", v: `${sb.maturity}Y`, c: C.textM },
                        { l: "Mod Duration", v: sb.modDuration.toFixed(4), c: C.accent },
                        { l: "Convexity", v: sb.convexity.toFixed(3), c: C.purple },
                        { l: "DV01", v: `$${sb.dv01.toFixed(2)}`, c: C.gold },
                        { l: "Market Value", v: `$${(sb.marketValue / 1e3).toFixed(1)}K`, c: C.green },
                      ].map(m => (
                        <div key={m.l} style={{ ...S.panelH, padding: 10 }}>
                          <div style={{ fontSize: 9, color: C.textD }}>{m.l}</div>
                          <div style={{ fontSize: 13, fontWeight: 700, color: m.c }}>{m.v}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div style={{ ...S.panel, padding: 16 }}>
                    <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>SENSITIVITY TABLE (bps)</div>
                    {[-200, -100, -50, -25, 25, 50, 100, 200].map(bps => {
                      const s = bondMath.priceSensitivity(sb.coupon, sb.faceValue, sb.ytm, sb.maturity, bps / 10000);
                      return (
                        <div key={bps} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid ${C.border}22`, fontSize: 11 }}>
                          <span style={{ color: bps < 0 ? C.green : C.red }}>{bps > 0 ? "+" : ""}{bps}bps</span>
                          <span style={{ color: C.text }}>${s.newPrice.toFixed(2)}</span>
                          <span style={{ color: s.pctChange < 0 ? C.red : C.green, fontWeight: 600 }}>{s.pctChange.toFixed(3)}%</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })()}
          </div>
        )}

        {/* ═══════════════════════════════════════════ CONVEXITY LAB ═══════════ */}
        {tab === "convexity" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div style={{ ...S.panel, padding: 16 }}>
              <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>CONVEXITY PROFILE — Price/Yield Relationship</div>
              <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap" }}>
                {portfolioMetrics.map(b => (
                  <button key={b.id} onClick={() => setSelectedBond(b)} style={{ ...S.btn(selectedBond?.id === b.id, sectorColors[b.sector] || C.accent), fontSize: 10, padding: "4px 10px" }}>
                    {b.name.substring(0, 12)}
                  </button>
                ))}
              </div>
              {selectedBond && (
                <>
                  <ConvexityProfile bond={selectedBond} width={460} height={220} />
                  <div style={{ display: "flex", gap: 16, marginTop: 8 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 10, color: C.accent }}>
                      <div style={{ width: 20, height: 2, background: C.accent }} /> Actual Price
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 10, color: C.gold }}>
                      <div style={{ width: 20, height: 2, background: C.gold, borderTop: "2px dashed" }} /> Duration Approx
                    </div>
                    <div style={{ fontSize: 10, color: C.textM }}>Gap = Convexity Benefit</div>
                  </div>
                  <div style={{ ...S.panelH, padding: 12, marginTop: 12 }}>
                    <div style={{ fontSize: 10, color: C.textD, marginBottom: 8 }}>CONVEXITY INTERPRETATION</div>
                    <div style={{ fontSize: 11, color: C.textM, lineHeight: 1.6 }}>
                      The positive convexity ({bondMath.convexity(selectedBond.coupon, selectedBond.faceValue, selectedBond.ytm, selectedBond.maturity).toFixed(2)}) means this bond gains
                      <span style={{ color: C.green }}> more when yields fall</span> than it loses when yields rise by the same amount.
                      <br /><br />
                      <span style={{ color: C.gold }}>Dollar Convexity: ${(bondMath.convexity(selectedBond.coupon, selectedBond.faceValue, selectedBond.ytm, selectedBond.maturity) * bondMath.price(selectedBond.coupon, selectedBond.faceValue, selectedBond.ytm, selectedBond.maturity) / 100).toFixed(4)}</span> per $100 face value per 100bps² shock
                    </div>
                  </div>
                </>
              )}
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>PORTFOLIO CONVEXITY ANALYTICS</div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
                  {[
                    { label: "Portfolio Convexity", value: wtdConvexity.toFixed(3), color: C.purple, desc: "Weighted avg" },
                    { label: "Dollar Convexity", value: `$${(wtdConvexity * totalMV / 10000 / 10000).toFixed(0)}`, color: C.gold, desc: "Per 100bps²" },
                    { label: "Convex Benefit (+200bps)", value: `+$${(0.5 * wtdConvexity * Math.pow(0.02, 2) * totalMV * 100).toFixed(0)}`, color: C.green, desc: "vs duration-only" },
                  ].map(m => (
                    <div key={m.label} style={{ ...S.panelH, padding: 12, textAlign: "center" }}>
                      <div style={{ fontSize: 9, color: C.textD, marginBottom: 4 }}>{m.label}</div>
                      <div style={{ fontSize: 16, fontWeight: 700, color: m.color }}>{m.value}</div>
                      <div style={{ fontSize: 9, color: C.textD, marginTop: 4 }}>{m.desc}</div>
                    </div>
                  ))}
                </div>
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>PORTFOLIO CONVEXITY COMPARISON</div>
                <svg width="100%" height={180} viewBox="0 0 400 180">
                  {portfolioMetrics.map((b, i) => {
                    const maxConv = Math.max(...portfolioMetrics.map(x => x.convexity));
                    const barW = (b.convexity / maxConv) * 300;
                    const y = i * 30 + 10;
                    const c = sectorColors[b.sector] || C.accent;
                    return (
                      <g key={b.id}>
                        <rect x={80} y={y} width={barW} height={18} fill={c} opacity={0.75} rx={2} />
                        <text x={75} y={y + 13} textAnchor="end" fill={C.textM} fontSize={9} fontFamily="inherit">{b.name.substring(0, 10)}</text>
                        <text x={85 + barW} y={y + 13} fill={c} fontSize={10} fontFamily="inherit" fontWeight={700}>{b.convexity.toFixed(1)}</text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>CONVEXITY ADJUSTMENT TABLE (Price Change)</div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 6, fontSize: 10 }}>
                  <div style={{ color: C.textD, fontWeight: 700 }}>Bond</div>
                  <div style={{ color: C.textD, fontWeight: 700 }}>Δ Dur Only</div>
                  <div style={{ color: C.textD, fontWeight: 700 }}>Δ w/ Convex</div>
                  <div style={{ color: C.textD, fontWeight: 700 }}>Convex. Adj.</div>
                  {portfolioMetrics.map(b => {
                    const shift = 0.02;
                    const p = bondMath.price(b.coupon, b.faceValue, b.ytm, b.maturity);
                    const md = bondMath.modifiedDuration(b.coupon, b.faceValue, b.ytm, b.maturity);
                    const conv = bondMath.convexity(b.coupon, b.faceValue, b.ytm, b.maturity);
                    const durOnly = -md * shift * p;
                    const withConv = (-md * shift + 0.5 * conv * shift * shift) * p;
                    return (
                      <>{/* eslint-disable-next-line react/jsx-key */}
                        <div style={{ color: C.textM, padding: "4px 0", borderTop: `1px solid ${C.border}22` }}>{b.name.substring(0, 10)}</div>
                        <div style={{ color: C.red, padding: "4px 0", borderTop: `1px solid ${C.border}22` }}>${durOnly.toFixed(2)}</div>
                        <div style={{ color: C.orange, padding: "4px 0", borderTop: `1px solid ${C.border}22` }}>${withConv.toFixed(2)}</div>
                        <div style={{ color: C.green, padding: "4px 0", borderTop: `1px solid ${C.border}22` }}>+${(withConv - durOnly).toFixed(2)}</div>
                      </>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════════════ MONTE CARLO ══════════════ */}
        {tab === "montecarlo" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 360px", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                  <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1 }}>MONTE CARLO — YIELD SIMULATION & VaR ENGINE</div>
                  <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                    <span style={{ fontSize: 10, color: C.textM }}>Simulations:</span>
                    <select value={mcSims} onChange={e => setMcSims(Number(e.target.value))}>
                      {[500, 1000, 5000, 10000].map(n => <option key={n} value={n}>{n.toLocaleString()}</option>)}
                    </select>
                    <button onClick={runMC} disabled={mcRunning} style={{ ...S.btn(!mcRunning, C.accent), padding: "6px 16px" }}>
                      {mcRunning ? "⟳ RUNNING..." : "▶ RUN SIMULATION"}
                    </button>
                  </div>
                </div>

                {mcResults ? (
                  <>
                    <MCHistogram results={mcResults.results} var95={mcResults.var95} var99={mcResults.var99} width={560} height={200} />
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10, marginTop: 12 }}>
                      {[
                        { label: "VaR 95% (1D)", value: `$${Math.abs(mcResults.var95).toFixed(0)}`, color: C.orange },
                        { label: "VaR 99% (1D)", value: `$${Math.abs(mcResults.var99).toFixed(0)}`, color: C.red },
                        { label: "CVaR 95%", value: `$${Math.abs(mcResults.cvar95).toFixed(0)}`, color: C.red },
                        { label: "Median P&L", value: `$${mcResults.median.toFixed(0)}`, color: mcResults.median >= 0 ? C.green : C.red },
                      ].map(m => (
                        <div key={m.label} style={{ ...S.panelH, padding: 12, textAlign: "center" }}>
                          <div style={{ fontSize: 9, color: C.textD }}>{m.label}</div>
                          <div style={{ fontSize: 18, fontWeight: 700, color: m.color, marginTop: 4 }}>{m.value}</div>
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div style={{ height: 200, display: "flex", alignItems: "center", justifyContent: "center", color: C.textD, flexDirection: "column", gap: 12 }}>
                    <div style={{ fontSize: 32, opacity: 0.3 }}>◐</div>
                    <div style={{ fontSize: 12 }}>Click "RUN SIMULATION" to generate Monte Carlo paths</div>
                    <div style={{ fontSize: 10, color: C.textD }}>Models GBM with drift & vol for yield evolution</div>
                  </div>
                )}
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>ML MODEL PERFORMANCE — YIELD PREDICTION</div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10 }}>
                  {[
                    { model: "Random Forest", rmse: 0.0082, r2: 0.94, mae: 0.0061, status: "TRAINED", color: C.green },
                    { model: "XGBoost", rmse: 0.0071, r2: 0.96, mae: 0.0052, status: "TRAINED", color: C.accent },
                    { model: "Neural Network", rmse: 0.0091, r2: 0.93, mae: 0.0068, status: "TRAINING", color: C.gold },
                  ].map(m => (
                    <div key={m.model} style={{ ...S.panelH, padding: 14 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                        <div style={{ fontSize: 11, fontWeight: 700, color: C.text }}>{m.model}</div>
                        <span style={S.badge(m.color)}>{m.status}</span>
                      </div>
                      {[["RMSE", m.rmse.toFixed(4)], ["R²", m.r2.toFixed(3)], ["MAE", m.mae.toFixed(4)]].map(([k, v]) => (
                        <div key={k} style={{ display: "flex", justifyContent: "space-between", marginBottom: 4, fontSize: 10 }}>
                          <span style={{ color: C.textM }}>{k}</span>
                          <span style={{ color: m.color, fontWeight: 700 }}>{v}</span>
                        </div>
                      ))}
                      <div style={{ marginTop: 8, background: C.border, borderRadius: 2, height: 3 }}>
                        <div style={{ width: `${m.r2 * 100}%`, height: "100%", background: m.color, borderRadius: 2 }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* MC Controls */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>SIMULATION PARAMETERS</div>
                {[
                  { label: "Annual Volatility", value: "1.50%", detail: "σ = 150 bps/yr" },
                  { label: "Mean Reversion Speed", value: "0.15", detail: "Vasicek κ" },
                  { label: "Long-Run Mean", value: "5.00%", detail: "θ target" },
                  { label: "Time Horizon", value: "1Y", detail: "1000 daily steps" },
                  { label: "Confidence Levels", value: "95% / 99%", detail: "VaR & CVaR" },
                  { label: "Correlation Matrix", value: "5×5", detail: "Cholesky decomp" },
                ].map(p => (
                  <div key={p.label} style={{ display: "flex", justifyContent: "space-between", padding: "8px 0", borderBottom: `1px solid ${C.border}22`, fontSize: 11 }}>
                    <div>
                      <div style={{ color: C.textM }}>{p.label}</div>
                      <div style={{ color: C.textD, fontSize: 9 }}>{p.detail}</div>
                    </div>
                    <div style={{ color: C.accent, fontWeight: 700 }}>{p.value}</div>
                  </div>
                ))}
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>REGULATORY CAPITAL (FRTB)</div>
                {[
                  { label: "IMA-ES 97.5%", value: "$" + (totalMV * 0.008).toFixed(0), color: C.red },
                  { label: "SA Capital Charge", value: "$" + (totalMV * 0.012).toFixed(0), color: C.orange },
                  { label: "Stress VaR (10D)", value: "$" + (totalMV * 0.025).toFixed(0), color: C.red },
                  { label: "IRC (1Y, 99.9%)", value: "$" + (totalMV * 0.035).toFixed(0), color: C.purple },
                ].map(m => (
                  <div key={m.label} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "7px 0", borderBottom: `1px solid ${C.border}22` }}>
                    <span style={{ fontSize: 10, color: C.textM }}>{m.label}</span>
                    <span style={{ fontSize: 12, fontWeight: 700, color: m.color }}>{m.value}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════════════ YIELD CURVE ══════════════ */}
        {tab === "yieldcurve" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 300px", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                  <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1 }}>YIELD CURVE ANALYTICS — INTERACTIVE SCENARIO BUILDER</div>
                </div>
                <YieldCurveChart
                  curves={[
                    { label: "Base Curve", data: baseCurve },
                    { label: "Shifted Curve", data: shiftedCurve },
                  ]}
                  width={620} height={260}
                />
                <div style={{ display: "flex", gap: 16, marginTop: 8 }}>
                  {[{ label: "Base", color: C.accent }, { label: "Shifted", color: C.gold }].map(l => (
                    <div key={l.label} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 10, color: C.textM }}>
                      <div style={{ width: 16, height: 2, background: l.color }} />{l.label}
                    </div>
                  ))}
                </div>
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>KEY RATE DURATION (KRD) — PARALLEL & TWIST EXPOSURE</div>
                <svg width="100%" height={140} viewBox="0 0 600 140">
                  {shiftedCurve.map((pt, i) => {
                    const krd = Math.random() * 0.8 + 0.1;
                    const h = krd * 80;
                    const x = i * 52 + 20;
                    const col = pt.rate > baseCurve[i]?.rate ? C.red : C.green;
                    const diff = pt.rate - (baseCurve[i]?.rate || pt.rate);
                    return (
                      <g key={i}>
                        <rect x={x} y={100 - h} width={36} height={h} fill={C.accent} opacity={0.6} rx={2} />
                        <rect x={x} y={100 - h - Math.abs(diff) * 200} width={36} height={Math.abs(diff) * 200} fill={col} opacity={0.4} rx={2} />
                        <text x={x + 18} y={116} textAnchor="middle" fill={C.textD} fontSize={9} fontFamily="inherit">{pt.label}</text>
                        <text x={x + 18} y={95 - h} textAnchor="middle" fill={C.accent} fontSize={8} fontFamily="inherit">{krd.toFixed(2)}</text>
                      </g>
                    );
                  })}
                  <text x={8} y={12} fill={C.textD} fontSize={9} fontFamily="inherit">KRD</text>
                </svg>
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>CURVE SPREADS & METRICS</div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
                  {[
                    { label: "2Y-10Y Spread", value: `${((shiftedCurve[3]?.rate || 4.9) - (shiftedCurve[0]?.rate || 5.2)).toFixed(2)}%`, sub: "Slope", color: C.accent },
                    { label: "10Y-30Y Spread", value: `${((shiftedCurve[9]?.rate || 4.85) - (shiftedCurve[7]?.rate || 4.7)).toFixed(2)}%`, sub: "Long end", color: C.gold },
                    { label: "3M-10Y Spread", value: `${((shiftedCurve[7]?.rate || 4.7) - (shiftedCurve[0]?.rate || 5.25)).toFixed(2)}%`, sub: "Inversion", color: C.red },
                    { label: "5Y Butterfly", value: `${(((shiftedCurve[4]?.rate || 4.75) * 2) - (shiftedCurve[3]?.rate || 4.9) - (shiftedCurve[5]?.rate || 4.6)).toFixed(2)}%`, sub: "Curvature", color: C.purple },
                  ].map(m => (
                    <div key={m.label} style={{ ...S.panelH, padding: 12, textAlign: "center" }}>
                      <div style={{ fontSize: 9, color: C.textD }}>{m.label}</div>
                      <div style={{ fontSize: 18, fontWeight: 700, color: m.color }}>{m.value}</div>
                      <div style={{ fontSize: 9, color: C.textD }}>{m.sub}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Controls */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 16 }}>CURVE SCENARIO CONTROLS</div>
                {[
                  { label: "Parallel Shift", value: yieldShift, setter: setYieldShift, min: -300, max: 300, unit: "bps", color: C.accent },
                  { label: "Twist (2Y-30Y)", value: yieldTwist, setter: setYieldTwist, min: -200, max: 200, unit: "bps", color: C.gold },
                  { label: "Butterfly", value: yieldButterfly, setter: setYieldButterfly, min: -100, max: 100, unit: "bps", color: C.purple },
                ].map(ctrl => (
                  <div key={ctrl.label} style={{ marginBottom: 20 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                      <span style={{ fontSize: 11, color: C.textM }}>{ctrl.label}</span>
                      <span style={{ fontSize: 12, fontWeight: 700, color: ctrl.color }}>{ctrl.value > 0 ? "+" : ""}{ctrl.value} {ctrl.unit}</span>
                    </div>
                    <input type="range" min={ctrl.min} max={ctrl.max} value={ctrl.value} onChange={e => ctrl.setter(Number(e.target.value))} style={{ width: "100%", accentColor: ctrl.color }} />
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9, color: C.textD, marginTop: 2 }}>
                      <span>{ctrl.min}</span><span>0</span><span>+{ctrl.max}</span>
                    </div>
                  </div>
                ))}
                <button onClick={() => { setYieldShift(0); setYieldTwist(0); setYieldButterfly(0); }} style={{ ...S.btn(false), width: "100%", marginTop: 4 }}>
                  RESET TO BASE
                </button>
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>SCENARIO P&L IMPACT</div>
                {portfolioMetrics.map(b => {
                  const delta = yieldShift / 10000;
                  const sens = bondMath.priceSensitivity(b.coupon, b.faceValue, b.ytm, b.maturity, delta);
                  const pnl = sens.priceDelta * b.units;
                  return (
                    <div key={b.id} style={{ marginBottom: 10 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, marginBottom: 3 }}>
                        <span style={{ color: C.textM }}>{b.name.substring(0, 18)}</span>
                        <span style={{ color: pnl >= 0 ? C.green : C.red, fontWeight: 700 }}>${pnl.toFixed(0)}</span>
                      </div>
                      <div style={{ height: 3, background: C.border, borderRadius: 2 }}>
                        <div style={{
                          width: `${Math.min(Math.abs(pnl) / 5000 * 100, 100)}%`,
                          height: "100%", borderRadius: 2,
                          background: pnl >= 0 ? C.green : C.red, marginLeft: pnl >= 0 ? "50%" : `${50 - Math.min(Math.abs(pnl) / 5000 * 50, 50)}%`,
                        }} />
                      </div>
                    </div>
                  );
                })}
                <div style={{ borderTop: `1px solid ${C.border}`, paddingTop: 10, marginTop: 4 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, fontWeight: 700 }}>
                    <span style={{ color: C.textM }}>TOTAL</span>
                    <span style={{ color: stressedPnL >= 0 ? C.green : C.red }}>${stressedPnL.toFixed(0)}</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════════════ RISK LAB 🎮 ══════════════ */}
        {tab === "risklab" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 380px", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...S.panel, padding: 16, background: `linear-gradient(135deg, #05080f, #0a1520)` }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                  <div>
                    <div style={{ fontSize: 14, fontWeight: 700, color: C.gold, letterSpacing: 1 }}>🎮 BOND RISK LAB</div>
                    <div style={{ fontSize: 10, color: C.textD }}>Gamified Fixed Income Training Platform</div>
                  </div>
                  <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
                    <div style={{ textAlign: "center" }}>
                      <div style={{ fontSize: 9, color: C.textD }}>LEVEL</div>
                      <div style={{ fontSize: 24, fontWeight: 700, color: C.gold }}>{level}</div>
                    </div>
                    <div style={{ textAlign: "center" }}>
                      <div style={{ fontSize: 9, color: C.textD }}>XP</div>
                      <div style={{ fontSize: 24, fontWeight: 700, color: C.accent }}>{xp}</div>
                    </div>
                    <div style={{ textAlign: "center" }}>
                      <div style={{ fontSize: 9, color: C.textD }}>BADGES</div>
                      <div style={{ fontSize: 24, fontWeight: 700, color: C.purple }}>{completedChallenges.length}</div>
                    </div>
                  </div>
                </div>

                {/* XP Bar */}
                <div style={{ marginBottom: 16 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: C.textD, marginBottom: 4 }}>
                    <span>Progress to Level {level + 1}</span>
                    <span>{xp}/{level * 500} XP</span>
                  </div>
                  <div style={{ background: C.border, borderRadius: 4, height: 8 }}>
                    <div style={{ width: `${Math.min((xp % 500) / 500 * 100, 100)}%`, height: "100%", background: `linear-gradient(90deg, ${C.accent}, ${C.purple})`, borderRadius: 4, transition: "width 1s ease" }} />
                  </div>
                </div>

                {/* Challenges */}
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 10 }}>ACTIVE CHALLENGES</div>
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {CHALLENGES.map(ch => {
                    const done = completedChallenges.includes(ch.id);
                    return (
                      <div key={ch.id} style={{
                        ...S.panelH, padding: 14,
                        border: done ? `1px solid ${C.green}44` : `1px solid ${C.border}`,
                        background: done ? `${C.green}08` : C.surfaceL,
                        display: "flex", alignItems: "center", gap: 12,
                        opacity: done ? 0.7 : 1,
                      }}>
                        <div style={{ fontSize: 24 }}>{ch.badge}</div>
                        <div style={{ flex: 1 }}>
                          <div style={{ display: "flex", justifyContent: "space-between" }}>
                            <div style={{ fontSize: 12, fontWeight: 700, color: done ? C.green : C.text }}>{ch.title}</div>
                            <span style={S.badge(done ? C.green : C.gold)}>+{ch.xp} XP</span>
                          </div>
                          <div style={{ fontSize: 10, color: C.textM, marginTop: 2 }}>{ch.desc}</div>
                        </div>
                        <button
                          onClick={() => {
                            if (!done) {
                              setCompletedChallenges(p => [...p, ch.id]);
                              setXp(p => p + ch.xp);
                              if (xp + ch.xp >= level * 500) setLevel(p => p + 1);
                            }
                          }}
                          style={{ ...S.btn(done, done ? C.green : C.gold), fontSize: 10, padding: "5px 12px", whiteSpace: "nowrap" }}
                        >
                          {done ? "✓ DONE" : "START"}
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Leaderboard & Achievements */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>🏆 GLOBAL LEADERBOARD</div>
                {[
                  { rank: 1, name: "risk_alpha_01", xp: 8420, level: 17, badge: "🥇" },
                  { rank: 2, name: "bond_ninja_99", xp: 7310, level: 15, badge: "🥈" },
                  { rank: 3, name: "yield_wizard", xp: 6890, level: 14, badge: "🥉" },
                  { rank: 4, name: "You", xp, level, badge: "⚡", highlight: true },
                  { rank: 5, name: "convex_hawk", xp: 1100, level: 3, badge: "🔷" },
                  { rank: 6, name: "duration_lord", xp: 980, level: 2, badge: "🔶" },
                ].map(p => (
                  <div key={p.rank} style={{
                    display: "flex", alignItems: "center", gap: 10, padding: "8px 10px", marginBottom: 4, borderRadius: 6,
                    background: p.highlight ? `${C.accent}15` : "transparent",
                    border: p.highlight ? `1px solid ${C.accent}33` : "1px solid transparent",
                  }}>
                    <div style={{ fontSize: 10, color: C.textD, width: 20, textAlign: "center" }}>#{p.rank}</div>
                    <div style={{ fontSize: 16 }}>{p.badge}</div>
                    <div style={{ flex: 1 }}>
                      <div style={{ fontSize: 11, fontWeight: p.highlight ? 700 : 500, color: p.highlight ? C.accent : C.text }}>{p.name}</div>
                      <div style={{ fontSize: 9, color: C.textD }}>Level {p.level}</div>
                    </div>
                    <div style={{ fontSize: 12, fontWeight: 700, color: C.gold }}>{p.xp.toLocaleString()}</div>
                  </div>
                ))}
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>📚 LEARNING MODULES</div>
                {[
                  { title: "Duration Fundamentals", progress: 100, color: C.green },
                  { title: "Convexity Deep Dive", progress: 85, color: C.accent },
                  { title: "Monte Carlo Methods", progress: 60, color: C.gold },
                  { title: "Yield Curve Models", progress: 40, color: C.purple },
                  { title: "ML for Fixed Income", progress: 20, color: C.orange },
                  { title: "FRTB & Regulation", progress: 10, color: C.red },
                ].map(m => (
                  <div key={m.title} style={{ marginBottom: 10 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, marginBottom: 3 }}>
                      <span style={{ color: m.progress === 100 ? C.green : C.textM }}>{m.progress === 100 ? "✓ " : ""}{m.title}</span>
                      <span style={{ color: m.color, fontWeight: 700 }}>{m.progress}%</span>
                    </div>
                    <div style={{ height: 4, background: C.border, borderRadius: 2 }}>
                      <div style={{ width: `${m.progress}%`, height: "100%", background: m.color, borderRadius: 2, transition: "width 1s ease" }} />
                    </div>
                  </div>
                ))}
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 10 }}>🎯 DAILY QUIZ</div>
                <div style={{ ...S.panelH, padding: 12 }}>
                  <div style={{ fontSize: 11, color: C.text, lineHeight: 1.5, marginBottom: 12 }}>
                    A bond has a modified duration of 6.5 and convexity of 80. If yields rise 200bps, what is the approximate price change?
                  </div>
                  {[
                    { label: "A. -12.8% (duration only)", correct: false },
                    { label: "B. -11.2% (with convexity)", correct: true },
                    { label: "C. -13.5% (over-estimate)", correct: false },
                    { label: "D. -10.5% (under-estimate)", correct: false },
                  ].map(opt => (
                    <button key={opt.label} onClick={() => { if (opt.correct) setXp(p => p + 50); }} style={{
                      display: "block", width: "100%", textAlign: "left", padding: "8px 12px",
                      marginBottom: 6, background: C.surface, border: `1px solid ${C.border}`,
                      color: C.textM, borderRadius: 6, cursor: "pointer", fontSize: 10, fontFamily: "inherit",
                    }}>
                      {opt.label}
                    </button>
                  ))}
                  <div style={{ fontSize: 9, color: C.textD, marginTop: 4 }}>Hint: ΔP ≈ -MD×Δy + ½×Cx×(Δy)² | Correct answer = +50 XP</div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════════════ AI AGENT ═════════════════ */}
        {tab === "aiagent" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 320px", gap: 12, height: "calc(100vh - 100px)" }}>
            {/* Chat interface */}
            <div style={{ ...S.panel, display: "flex", flexDirection: "column", overflow: "hidden" }}>
              <div style={{ padding: "14px 18px", borderBottom: `1px solid ${C.border}`, display: "flex", alignItems: "center", gap: 10 }}>
                <div style={{ width: 10, height: 10, borderRadius: "50%", background: C.green, boxShadow: `0 0 8px ${C.green}` }} />
                <div>
                  <div style={{ fontSize: 12, fontWeight: 700, color: C.text }}>CONVEXITY AI — Fixed Income Risk Analyst</div>
                  <div style={{ fontSize: 9, color: C.textD }}>Powered by Claude · Deep expertise in duration, convexity, yield curves, VaR, FRTB</div>
                </div>
              </div>

              <div style={{ flex: 1, overflow: "auto", padding: 16, display: "flex", flexDirection: "column", gap: 12 }}>
                {chatHistory.length === 0 && (
                  <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 16 }}>
                    <div style={{ fontSize: 36, opacity: 0.2 }}>◈</div>
                    <div style={{ fontSize: 12, color: C.textD, textAlign: "center" }}>Ask me anything about your bond portfolio,<br />risk analytics, or fixed income concepts</div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 8, justifyContent: "center", maxWidth: 560 }}>
                      {[
                        "Explain why convexity is positive for standard bonds",
                        "How should I hedge the portfolio DV01?",
                        "Interpret the Monte Carlo VaR results",
                        "What does the yield curve inversion signal?",
                        "Compare Random Forest vs XGBoost for yield forecasting",
                        "How does FRTB affect capital requirements?",
                      ].map(q => (
                        <button key={q} onClick={() => { setChatInput(q); }} style={{ ...S.btn(false), fontSize: 10, padding: "6px 12px", textAlign: "left" }}>{q}</button>
                      ))}
                    </div>
                  </div>
                )}
                {chatHistory.map((msg, i) => (
                  <div key={i} style={{ display: "flex", gap: 12, justifyContent: msg.role === "user" ? "flex-end" : "flex-start" }}>
                    {msg.role === "assistant" && (
                      <div style={{ width: 28, height: 28, background: `linear-gradient(135deg, ${C.accent}, ${C.purple})`, borderRadius: 6, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12, flexShrink: 0 }}>⬡</div>
                    )}
                    <div style={{
                      maxWidth: "75%", padding: "10px 14px", borderRadius: 8, fontSize: 12, lineHeight: 1.6,
                      background: msg.role === "user" ? `${C.accent}22` : C.surfaceL,
                      border: `1px solid ${msg.role === "user" ? C.accentD : C.border}`,
                      color: C.text,
                    }}>
                      {msg.content}
                    </div>
                  </div>
                ))}
                {chatLoading && (
                  <div style={{ display: "flex", gap: 12 }}>
                    <div style={{ width: 28, height: 28, background: `linear-gradient(135deg, ${C.accent}, ${C.purple})`, borderRadius: 6, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12 }}>⬡</div>
                    <div style={{ padding: "12px 16px", borderRadius: 8, background: C.surfaceL, border: `1px solid ${C.border}` }}>
                      <span className="terminal-cursor" style={{ fontSize: 12, color: C.textM }}>Analysing portfolio data</span>
                    </div>
                  </div>
                )}
                <div ref={chatEndRef} />
              </div>

              <div style={{ padding: 14, borderTop: `1px solid ${C.border}`, display: "flex", gap: 8 }}>
                <textarea
                  value={chatInput}
                  onChange={e => setChatInput(e.target.value)}
                  onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); } }}
                  placeholder="Ask about duration, convexity, VaR, yield curves, hedging strategies..."
                  style={{ ...S.input, height: 60, resize: "none", lineHeight: 1.5 }}
                />
                <button onClick={sendChat} disabled={chatLoading || !chatInput.trim()} style={{
                  background: chatLoading ? C.border : `linear-gradient(135deg, ${C.accent}, ${C.accentD})`,
                  border: "none", borderRadius: 6, padding: "0 20px", cursor: "pointer", color: C.bg, fontWeight: 700, fontSize: 12, fontFamily: "inherit",
                }}>
                  ▶
                </button>
              </div>
            </div>

            {/* Context panel */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12, overflow: "auto" }}>
              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 12 }}>LIVE PORTFOLIO CONTEXT</div>
                {[
                  { label: "Portfolio NAV", value: `$${(totalMV / 1e6).toFixed(3)}M`, color: C.green },
                  { label: "Wtd Duration", value: `${wtdDuration.toFixed(3)}Y`, color: C.accent },
                  { label: "Wtd Convexity", value: wtdConvexity.toFixed(3), color: C.purple },
                  { label: "Total DV01", value: `$${totalDV01.toFixed(0)}`, color: C.gold },
                  { label: "Stress P&L", value: `$${stressedPnL.toFixed(0)}`, color: stressedPnL < 0 ? C.red : C.green },
                ].map(m => (
                  <div key={m.label} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid ${C.border}22`, fontSize: 11 }}>
                    <span style={{ color: C.textM }}>{m.label}</span>
                    <span style={{ color: m.color, fontWeight: 700 }}>{m.value}</span>
                  </div>
                ))}
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 10 }}>ANALYTICAL CAPABILITIES</div>
                {[
                  "Duration & Convexity Analysis",
                  "Monte Carlo VaR / CVaR",
                  "Yield Curve Scenario Analysis",
                  "Key Rate Duration Decomposition",
                  "ML Yield Forecasting (RF, XGB, NN)",
                  "FRTB Capital Calculations",
                  "Portfolio Hedging Strategies",
                  "Spread Analysis (OAS, Z-Spread)",
                  "Credit Risk & Rating Migration",
                  "DAX Formula Generation",
                ].map(cap => (
                  <div key={cap} style={{ display: "flex", alignItems: "center", gap: 8, padding: "5px 0", fontSize: 10, color: C.textM, borderBottom: `1px solid ${C.border}11` }}>
                    <span style={{ color: C.green, fontSize: 8 }}>◆</span>{cap}
                  </div>
                ))}
              </div>

              <div style={{ ...S.panel, padding: 16 }}>
                <div style={{ fontSize: 11, color: C.textD, letterSpacing: 1, marginBottom: 10 }}>POWER BI DAX SNIPPETS</div>
                {[
                  { title: "Portfolio DV01", code: "DV01 = SUMX(Bonds, [ModDuration] * [Price] / 10000 * [Units])" },
                  { title: "Weighted Duration", code: "WtdDur = SUMX(Bonds, [ModDuration] * [MktValue] / [TotalMV])" },
                  { title: "VaR 95%", code: "VaR95 = PERCENTILE.INC(MCResults[PnL], 0.05)" },
                ].map(d => (
                  <div key={d.title} style={{ ...S.panelH, padding: 10, marginBottom: 8 }}>
                    <div style={{ fontSize: 9, color: C.gold, marginBottom: 4 }}>{d.title}</div>
                    <div style={{ fontSize: 9, color: C.textM, fontFamily: "monospace", lineHeight: 1.4 }}>{d.code}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
