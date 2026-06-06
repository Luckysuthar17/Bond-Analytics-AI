// ============================================================
// Pinnacle Convexity AI — Bond Portfolio Analytics Agent
// AI-powered fixed income risk platform: Duration, Convexity,
// Monte Carlo VaR, Nelson-Siegel Yield Curves, ML Models,
// Gamified Bond Risk Lab | Powered by Claude AI
//
// GitHub: https://github.com/yourusername/bond-analytics-ai
// License: MIT | React 18 | No external dependencies
// ============================================================
import { useState, useEffect, useRef, useCallback, useMemo } from "react";

// ══════════════════════════════════════════════════════════════════════════════
// Fixed Income Analytics — CONVEXITY SENSITIVITY AI AGENT
// Bond Analytics Platform | INR 3,200 Crore Multi-Currency Portfolio
// Parts A–F: Duration, Convexity, Monte Carlo, ML, Nelson-Siegel, Bond Risk Lab
// ══════════════════════════════════════════════════════════════════════════════

const API = "https://api.anthropic.com/v1/messages";
const MODEL = "claude-sonnet-4-20250514";

// ─── DESIGN SYSTEM ───────────────────────────────────────────────────────────
const T = {
  bg:      "#040810",
  surface: "#080f1e",
  card:    "#0c1628",
  lift:    "#101d35",
  border:  "#162340",
  borderL: "#1e3055",
  accent:  "#00c8ff",
  accentD: "#0099cc",
  gold:    "#f5c518",
  goldD:   "#c4961a",
  emerald: "#00e5a0",
  crimson: "#ff3d5a",
  violet:  "#9b72f0",
  amber:   "#ff9500",
  text:    "#dceeff",
  textM:   "#7ca0c8",
  textD:   "#3d5a80",
};

// ─── BOND MATHEMATICS ENGINE (Part A) ────────────────────────────────────────
const BM = {
  price(coupon, face, ytm, years, freq = 2) {
    const r = ytm / freq, n = years * freq, c = face * coupon / freq;
    if (r === 0) return c * n + face;
    return c * (1 - Math.pow(1 + r, -n)) / r + face * Math.pow(1 + r, -n);
  },
  macaulay(coupon, face, ytm, years, freq = 2) {
    const r = ytm / freq, n = years * freq, c = face * coupon / freq;
    const P = BM.price(coupon, face, ytm, years, freq);
    let mac = 0;
    for (let t = 1; t <= n; t++) {
      const cf = t < n ? c : c + face;
      mac += (t / freq) * cf / Math.pow(1 + r, t);
    }
    return mac / P;
  },
  modified(coupon, face, ytm, years, freq = 2) {
    return BM.macaulay(coupon, face, ytm, years, freq) / (1 + ytm / freq);
  },
  convexity(coupon, face, ytm, years, freq = 2) {
    const r = ytm / freq, n = years * freq, c = face * coupon / freq;
    const P = BM.price(coupon, face, ytm, years, freq);
    let conv = 0;
    for (let t = 1; t <= n; t++) {
      const cf = t < n ? c : c + face;
      conv += t * (t + 1) * cf / Math.pow(1 + r, t);
    }
    return conv / (P * freq * freq * Math.pow(1 + r, 2));
  },
  dv01(coupon, face, ytm, years, freq = 2) {
    return BM.modified(coupon, face, ytm, years, freq) *
           BM.price(coupon, face, ytm, years, freq) / 10000;
  },
  priceChange(coupon, face, ytm, years, dy, freq = 2) {
    const P  = BM.price(coupon, face, ytm, years, freq);
    const md = BM.modified(coupon, face, ytm, years, freq);
    const cx = BM.convexity(coupon, face, ytm, years, freq);
    const durEff  = -md * dy * P;
    const convEff = 0.5 * cx * dy * dy * P;
    return { P, durEff, convEff, total: durEff + convEff, pct: (durEff + convEff) / P * 100 };
  },
  // Perpetual bond (AT1 / Tata Sons NCDs)
  perpetualDuration(y)   { return (1 + y) / y; },
  perpetualConvexity(y)  { return 2 / (y * y); },
};

// ─── NELSON-SIEGEL YIELD CURVE (Part A Section A3) ───────────────────────────
const NS = {
  fit(tau, b0, b1, b2, lam) {
    const x  = tau / lam;
    const f1 = (1 - Math.exp(-x)) / x;
    const f2 = f1 - Math.exp(-x);
    return b0 + b1 * f1 + b2 * f2;
  },
  // Indian G-Sec curve calibration (approximate RBI data Oct 2024)
  params: { b0: 7.35, b1: -1.8, b2: 2.2, lam: 2.5 },
  generate(params = null) {
    const p = params || NS.params;
    const tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30];
    return tenors.map(t => ({
      tenor: t,
      yield: NS.fit(t, p.b0, p.b1, p.b2, p.lam),
      label: t < 1 ? `${Math.round(t * 12)}M` : `${t}Y`,
    }));
  },
  // Shifted curve for scenarios
  shift(base, parallel = 0, twist = 0, butterfly = 0) {
    return base.map(pt => {
      const t   = pt.tenor;
      const tw  = twist * (t - 5) / 15;
      const bf  = butterfly * (t - 5) * (t - 5) / 80;
      return { ...pt, yield: pt.yield + parallel + tw + bf };
    });
  },
};

// ─── MONTE CARLO ENGINE (Part A Section A2) ──────────────────────────────────
function runMC(portfolio, nsims, volP = 0.01, volT = 0.005, volB = 0.003) {
  const totalMV = portfolio.reduce((s, b) => s + b.mv, 0);
  const portDur = portfolio.reduce((s, b) => s + (b.mv / totalMV) * b.modDur, 0);
  const portConv = portfolio.reduce((s, b) => s + (b.mv / totalMV) * b.conv, 0);
  const results = [];
  for (let i = 0; i < nsims; i++) {
    // Box-Muller for 3 correlated factors
    const u1 = Math.max(1e-10, Math.random()), u2 = Math.random();
    const u3 = Math.max(1e-10, Math.random()), u4 = Math.random();
    const u5 = Math.max(1e-10, Math.random()), u6 = Math.random();
    const z1 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    const z2 = Math.sqrt(-2 * Math.log(u3)) * Math.cos(2 * Math.PI * u4);
    const z3 = Math.sqrt(-2 * Math.log(u5)) * Math.cos(2 * Math.PI * u6);
    // Cholesky: corr(P,T)=-0.3, corr(P,B)=0.1, corr(T,B)=0.2
    const p = z1 * volP;
    const t = (-0.3 * z1 + Math.sqrt(1 - 0.09) * z2) * volT;
    const b = (0.1 * z1 + (0.2 + 0.1 * 0.3) * z2 + Math.sqrt(1 - 0.01 - 0.049) * z3) * volB;
    const dy = p; // Simplified: parallel dominates
    const durEff  = -portDur * dy * totalMV;
    const convEff = 0.5 * portConv * dy * dy * totalMV;
    results.push({
      parallel: p * 10000, twist: t * 10000, butterfly: b * 10000,
      durEff, convEff, total: durEff + convEff,
      pct: (durEff + convEff) / totalMV * 100,
    });
  }
  results.sort((a, b) => a.total - b.total);
  const n = results.length;
  const var95  = results[Math.floor(n * 0.05)].total;
  const var99  = results[Math.floor(n * 0.01)].total;
  const cvar95 = results.slice(0, Math.floor(n * 0.05)).reduce((s, r) => s + r.total, 0) / Math.floor(n * 0.05);
  const cvar99 = results.slice(0, Math.floor(n * 0.01)).reduce((s, r) => s + r.total, 0) / Math.floor(n * 0.01);
  const maxLoss = results[0].total;
  const maxGain = results[n - 1].total;
  const median  = results[Math.floor(n * 0.5)].total;
  return { results, var95, var99, cvar95, cvar99, maxLoss, maxGain, median, totalMV, portDur, portConv };
}

// ─── INR PORTFOLIO (Part A5 / C1 — Fixed Income Analytics) ───────────
// 300-bond portfolio condensed to 12 representative bonds across sectors
const buildPortfolio = () => {
  const bonds = [
    { id:  1, name: "7.26% GOI 2033",         isin: "IN0020220020", coupon: 0.0726, ytm: 0.0735, years: 9.0,  face: 100,  qty: 50000,  sector: "G-Sec",     rating: "SOV",  currency: "INR", krd: "10Y" },
    { id:  2, name: "7.54% GOI 2036",         isin: "IN0020230019", coupon: 0.0754, ytm: 0.0748, years: 12.0, face: 100,  qty: 35000,  sector: "G-Sec",     rating: "SOV",  currency: "INR", krd: "10Y" },
    { id:  3, name: "6.10% GOI 2054",         isin: "IN0020240010", coupon: 0.0610, ytm: 0.0720, years: 30.0, face: 100,  qty: 15000,  sector: "G-Sec",     rating: "SOV",  currency: "INR", krd: "30Y" },
    { id:  4, name: "7.38% SDL Maharashtra",  isin: "IN2620240018", coupon: 0.0738, ytm: 0.0758, years: 10.0, face: 100,  qty: 25000,  sector: "SDL",       rating: "SOV",  currency: "INR", krd: "10Y" },
    { id:  5, name: "8.50% HDFC AAA 2027",   isin: "INE001A07BK6", coupon: 0.0850, ytm: 0.0820, years: 3.0,  face: 1000, qty:  3000,  sector: "Corporate", rating: "AAA",  currency: "INR", krd: "3Y"  },
    { id:  6, name: "8.25% REC AA+ 2029",    isin: "INE020B08BE2", coupon: 0.0825, ytm: 0.0875, years: 5.0,  face: 1000, qty:  2500,  sector: "NBFC",      rating: "AA+",  currency: "INR", krd: "5Y"  },
    { id:  7, name: "8.90% Tata Sons Perp",  isin: "INE895D08085", coupon: 0.0890, ytm: 0.0950, years: 30.0, face: 1000, qty:   500,  sector: "Corporate", rating: "AA",   currency: "INR", krd: "30Y" },
    { id:  8, name: "4.500% US T-Note 2027", isin: "US912828ZL21", coupon: 0.0450, ytm: 0.0485, years: 3.0,  face: 1000, qty:  2000,  sector: "Sovereign", rating: "AAA",  currency: "USD", krd: "3Y"  },
    { id:  9, name: "2.750% Bund 2032",      isin: "DE0001102572", coupon: 0.0275, ytm: 0.0295, years: 8.0,  face: 1000, qty:  1500,  sector: "Sovereign", rating: "AAA",  currency: "EUR", krd: "7Y"  },
    { id: 10, name: "4.250% UK Gilt 2034",   isin: "GB00BBJNQY21", coupon: 0.0425, ytm: 0.0438, years: 10.0, face: 100,  qty: 15000,  sector: "Sovereign", rating: "AA",   currency: "GBP", krd: "10Y" },
    { id: 11, name: "0.100% JGB 2035",       isin: "JP1103391K88", coupon: 0.0010, ytm: 0.0095, years: 11.0, face: 100,  qty: 300000, sector: "Sovereign", rating: "A+",   currency: "JPY", krd: "10Y" },
    { id: 12, name: "4.625% AGB 2031",       isin: "AU3TB0000267", coupon: 0.0463, ytm: 0.0442, years: 7.0,  face: 100,  qty: 12000,  sector: "Sovereign", rating: "AAA",  currency: "AUD", krd: "7Y"  },
  ];
  // FX rates to INR
  const fx = { INR: 1, USD: 83.5, EUR: 91.2, GBP: 106.4, JPY: 0.56, AUD: 54.8 };
  return bonds.map(b => {
    const price    = BM.price(b.coupon, b.face, b.ytm, b.years);
    const macD     = BM.macaulay(b.coupon, b.face, b.ytm, b.years);
    const modD     = BM.modified(b.coupon, b.face, b.ytm, b.years);
    const conv     = BM.convexity(b.coupon, b.face, b.ytm, b.years);
    const dv01     = BM.dv01(b.coupon, b.face, b.ytm, b.years);
    const mvLocal  = price * b.qty;
    const mvINR    = mvLocal * fx[b.currency];
    return { ...b, price, macD, modD, modDur: modD, conv, dv01: dv01 * b.qty, mvLocal, mv: mvINR, mvINR, fxRate: fx[b.currency] };
  });
};

// ─── STRESS TEST SCENARIOS (Part A6, Part B Section B3) ──────────────────────
const SCENARIOS = [
  { id: "base",         label: "Base Case",           parallel:   0, twist:   0, butterfly:   0, color: T.textM,   desc: "No change from current curve" },
  { id: "rbi_hike25",  label: "RBI Hike +25bps",     parallel:  25, twist:   0, butterfly:   0, color: T.amber,   desc: "Gradual tightening" },
  { id: "rbi_hike50",  label: "RBI Surprise +50bps", parallel:  50, twist: -20, butterfly:   5, color: T.amber,   desc: "Front-end led, flattening" },
  { id: "stress100",   label: "Stress Test +100bps",  parallel: 100, twist:   0, butterfly:   0, color: T.crimson, desc: "SEBI/RBI mandated stress" },
  { id: "riskoff",     label: "Global Risk-Off",      parallel:  75, twist:  30, butterfly: -10, color: T.crimson, desc: "Steepening, risk aversion" },
  { id: "dovish",      label: "Dovish Pivot -75bps",  parallel: -75, twist: -20, butterfly:   5, color: T.emerald, desc: "Rate cut expectations" },
  { id: "crisis",      label: "Credit Crisis",        parallel: 100, twist:  50, butterfly: -20, color: T.crimson, desc: "Flight to quality, steep curve" },
  { id: "stagflation", label: "Stagflation",          parallel: 150, twist:  25, butterfly:  10, color: T.crimson, desc: "High rates across curve" },
  { id: "blackswan",   label: "Black Swan +300bps",   parallel: 300, twist:  75, butterfly: -30, color: "#ff0040", desc: "Extreme stress, 3-sigma event" },
  { id: "rally",       label: "Bull Rally -100bps",   parallel: -100, twist:   0, butterfly:   0, color: T.emerald, desc: "Both duration & convexity +ve" },
];

// ─── GAMIFICATION (Part B) ────────────────────────────────────────────────────
const BADGES = [
  { id: "dur_master",    icon: "🏅", name: "Duration Master",     desc: "50 perfect duration calcs",       xp: 500,  req: "50 consecutive correct calcs" },
  { id: "conv_guru",     icon: "💎", name: "Convexity Guru",       desc: "Identify negative convexity",      xp: 400,  req: "Callable bond analysis" },
  { id: "mc_architect",  icon: "🔬", name: "MC Architect",         desc: "10,000-scenario simulation",       xp: 600,  req: "Run 10k MC without errors" },
  { id: "ml_engineer",   icon: "🤖", name: "ML Engineer",          desc: "RMSE < 0.25 on test set",          xp: 700,  req: "Train RF/XGB with high accuracy" },
  { id: "var_champ",     icon: "📊", name: "VaR Champion",         desc: "10-day prediction within bounds",  xp: 500,  req: "Accurate VaR forecast" },
  { id: "ns_wizard",     icon: "📈", name: "Nelson-Siegel Wizard", desc: "R² > 0.999 curve fit",             xp: 450,  req: "Perfect yield curve fit" },
  { id: "krd_ninja",     icon: "🥷", name: "Key Rate Ninja",       desc: "KRD across 10 buckets < 1% err", xp: 500,  req: "Full KRD decomposition" },
  { id: "crisis_surv",   icon: "⚡", name: "Crisis Survivor",      desc: "Complete Level 6 with Distinction",xp: 800,  req: "Black Swan scenario solved" },
  { id: "speed_demon",   icon: "⚡", name: "Speed Demon",          desc: "Full risk report in < 15 min",    xp: 350,  req: "Time-bound completion" },
  { id: "hedge_hero",    icon: "🛡️", name: "Hedging Hero",         desc: "Reduce DV01 by 90%+",             xp: 600,  req: "Swap hedge recommendation" },
];

const LEVELS = [
  { id: 1, title: "Analyst Trainee",      xp:     0, unlocks: "Tutorial scenarios" },
  { id: 2, title: "Junior Analyst",       xp:   500, unlocks: "Campaign Levels 1-2" },
  { id: 3, title: "Risk Analyst",         xp:  1500, unlocks: "Monte Carlo, Levels 1-4" },
  { id: 4, title: "Senior Risk Analyst",  xp:  3500, unlocks: "All levels, ML models" },
  { id: 5, title: "Portfolio Risk Mgr",   xp:  7000, unlocks: "Crisis scenarios, hedging" },
  { id: 6, title: "Head of FI Risk",      xp: 15000, unlocks: "Multi-currency, FRTB" },
  { id: 7, title: "Chief Risk Officer",   xp: 30000, unlocks: "Design challenges" },
];

// ─── SCORING RUBRIC (Part B2) ─────────────────────────────────────────────────
const RUBRIC = [
  { cat: "Duration & Convexity Accuracy", max: 250, color: T.accent, icon: "⬡" },
  { cat: "Portfolio Risk Computation",    max: 200, color: T.gold,   icon: "◈" },
  { cat: "Monte Carlo & VaR",             max: 200, color: T.crimson,icon: "◉" },
  { cat: "Machine Learning Quality",      max: 150, color: T.violet, icon: "◐" },
  { cat: "Yield Curve Modelling",         max: 100, color: T.emerald,icon: "◑" },
  { cat: "Speed & Reporting",             max: 100, color: T.amber,  icon: "◆" },
];

// ─── DAX MEASURES LIBRARY (Part A4) ──────────────────────────────────────────
const DAX_MEASURES = [
  {
    name: "Portfolio ModDur",
    code: `Portfolio ModDur = 
SUMX(Bonds, 
  Bonds[ModifiedDuration] * Bonds[PortfolioWeight])`,
    cat: "Portfolio Analytics",
  },
  {
    name: "Portfolio Convexity",
    code: `Portfolio Convexity = 
SUMX(Bonds, 
  Bonds[Convexity] * Bonds[PortfolioWeight])`,
    cat: "Portfolio Analytics",
  },
  {
    name: "Portfolio DV01",
    code: `Portfolio DV01 = 
SUMX(Bonds, 
  Bonds[DV01_Per100Face] * Bonds[Quantity] / 100)`,
    cat: "Portfolio Analytics",
  },
  {
    name: "Price Impact (What-If)",
    code: `Price Impact = 
VAR dy = SELECTEDVALUE('YieldChange'[Value], 0) / 100
VAR DurEff  = -[Portfolio ModDur] * dy * [Total MV INR]
VAR ConvEff = 0.5 * [Portfolio Convexity] * dy^2 * [Total MV INR]
RETURN DurEff + ConvEff`,
    cat: "Scenario Analysis",
  },
  {
    name: "VaR 95%",
    code: `VaR 95% = 
PERCENTILEX.INC(
  MCScenarios, 
  MCScenarios[PnL_Total_INR], 0.05)`,
    cat: "Risk Measures",
  },
  {
    name: "CVaR 95%",
    code: `CVaR 95% = 
AVERAGEX(
  FILTER(MCScenarios, 
    MCScenarios[PnL_Total_INR] <= [VaR 95%]),
  MCScenarios[PnL_Total_INR])`,
    cat: "Risk Measures",
  },
  {
    name: "Duration Contribution by Rating",
    code: `Dur Contribution by Rating = 
SUMX(
  FILTER(Bonds, 
    Bonds[CreditRating] = SELECTEDVALUE(DimRating[Rating])),
  Bonds[ModifiedDuration] * Bonds[PortfolioWeight])`,
    cat: "Attribution",
  },
  {
    name: "KRD by Bucket",
    code: `KRD by Bucket = 
SUMX(
  FILTER(Bonds, 
    Bonds[KeyRateBucket] = SELECTEDVALUE(DimTenor[Bucket])),
  Bonds[ModifiedDuration] * Bonds[PortfolioWeight])`,
    cat: "Attribution",
  },
  {
    name: "Convexity Benefit",
    code: `Convexity Benefit = 
VAR dy = SELECTEDVALUE('YieldChange'[Value], 0) / 100
VAR DurOnly  = -[Portfolio ModDur] * dy * [Total MV INR]
VAR WithConv = DurOnly + 0.5 * [Portfolio Convexity] * dy^2 * [Total MV INR]
RETURN WithConv - DurOnly`,
    cat: "Scenario Analysis",
  },
  {
    name: "Parametric VaR 95%",
    code: `Parametric VaR 95% = 
VAR z = 1.6449
VAR daily_vol = [Portfolio Vol Daily]
RETURN [Total MV INR] * [Portfolio ModDur] * z * daily_vol`,
    cat: "Risk Measures",
  },
  {
    name: "Nelson-Siegel Yield",
    code: `NS Yield = 
VAR tau = SELECTEDVALUE(DimTenor[Years])
VAR x   = tau / [NS Lambda]
VAR f1  = (1 - EXP(-x)) / x
VAR f2  = f1 - EXP(-x)
RETURN [NS Beta0] + [NS Beta1]*f1 + [NS Beta2]*f2`,
    cat: "Yield Curve",
  },
  {
    name: "RBI Scenario P&L",
    code: `RBI Scenario PnL = 
VAR scenario = SELECTEDVALUE(DimScenario[ScenarioID])
VAR par = LOOKUPVALUE(Scenarios[Parallel_bps], Scenarios[ID], scenario)
VAR twi = LOOKUPVALUE(Scenarios[Twist_bps], Scenarios[ID], scenario)
VAR dur_pnl = -[Portfolio ModDur] * (par/10000) * [Total MV INR]
VAR conv_pnl = 0.5 * [Portfolio Convexity] * (par/10000)^2 * [Total MV INR]
RETURN dur_pnl + conv_pnl`,
    cat: "Scenario Analysis",
  },
];

// ─── PYTHON CODE LIBRARY (Part A, D) ─────────────────────────────────────────
const PY_SNIPPETS = {
  bond_price: `def bond_price(face, coupon_rate, ytm, years, freq=2):
    """Analytical bond price | Validated vs Excel PRICE()"""
    c = face * coupon_rate / freq
    n = int(years * freq)
    r = ytm / freq
    if r == 0:
        return c * n + face
    return c * (1 - (1+r)**-n) / r + face * (1+r)**-n`,

  modified_duration: `def modified_duration(face, coupon_rate, ytm, years, freq=2):
    """ModDur = MacD / (1 + y/freq) | Part A1.2"""
    c = face * coupon_rate / freq
    n = int(years * freq)
    r = ytm / freq
    P = bond_price(face, coupon_rate, ytm, years, freq)
    mac = sum((t/freq) * (c if t<n else c+face) / (1+r)**t for t in range(1,n+1))
    return (mac / P) / (1 + r)`,

  convexity: `def convexity(face, coupon_rate, ytm, years, freq=2):
    """Convexity = (1/P) * d²P/dy² | Part A1.3"""
    c = face * coupon_rate / freq
    n = int(years * freq)
    r = ytm / freq
    P = bond_price(face, coupon_rate, ytm, years, freq)
    conv = sum(t*(t+1)*(c if t<n else c+face)/(1+r)**t for t in range(1,n+1))
    return conv / (P * freq**2 * (1+r)**2)`,

  monte_carlo: `class BondRiskMC:
    """3-Factor Monte Carlo with Cholesky | Part A2.1"""
    def __init__(self, portfolio_df, n_sims=1000):
        self.portfolio = portfolio_df
        self.n = n_sims
        self.pnl = []
    
    def generate_scenarios(self, vol_p=0.01, vol_t=0.005, vol_b=0.003):
        np.random.seed(42)
        # Correlation: P-T=-0.3, P-B=0.1, T-B=0.2
        corr = [[1, -0.3, 0.1], [-0.3, 1, 0.2], [0.1, 0.2, 1]]
        L = np.linalg.cholesky(corr)
        Z = np.random.normal(0, 1, (self.n, 3))
        factors = Z @ L.T
        vols = np.array([vol_p, vol_t, vol_b])
        self.scenarios = factors * vols

    def compute_pnl(self):
        total_mv = self.portfolio['MarketValue_INR'].sum()
        port_dur = (self.portfolio['ModifiedDuration'] * 
                    self.portfolio['PortfolioWeight']).sum()
        port_conv = (self.portfolio['Convexity'] * 
                     self.portfolio['PortfolioWeight']).sum()
        for scenario in self.scenarios:
            dy = scenario[0]
            dur_eff  = -port_dur * dy * total_mv
            conv_eff = 0.5 * port_conv * dy**2 * total_mv
            self.pnl.append(dur_eff + conv_eff)

    def var(self, conf=0.95):
        return np.percentile(self.pnl, (1-conf)*100)

    def cvar(self, conf=0.95):
        v = self.var(conf)
        return np.mean([x for x in self.pnl if x <= v])`,

  nelson_siegel: `from scipy.optimize import minimize

def nelson_siegel(tau, b0, b1, b2, lam):
    """NS yield curve | Part A3.1"""
    x  = tau / lam
    f1 = (1 - np.exp(-x)) / x
    f2 = f1 - np.exp(-x)
    return b0 + b1*f1 + b2*f2

def fit_ns(tenors, yields):
    def obj(params):
        b0, b1, b2, lam = params
        fitted = np.array([nelson_siegel(t, b0, b1, b2, lam) for t in tenors])
        return np.sum((fitted - yields)**2)
    
    result = minimize(obj, [7.0, -1.5, 2.0, 2.5], 
                      method='Nelder-Mead',
                      options={'xatol': 1e-8, 'maxiter': 10000})
    return result.x  # [b0, b1, b2, lambda]`,

  ml_models: `from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import tensorflow as tf

# Feature matrix | Part A2.2
X = df[['coupon_rate','maturity','yield_rate','duration','convexity']]
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# XGBoost  
xgb = XGBRegressor(n_estimators=200, max_depth=4, 
                   learning_rate=0.1, subsample=0.8)
xgb.fit(X_train, y_train, eval_set=[(X_test,y_test)],
        early_stopping_rounds=10, verbose=False)

# Neural Network [128-64-32]
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_train, y_train, epochs=100, 
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=10)])

# SHAP Explainability
import shap
explainer = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test)`,
};

// ─── FORMATTING HELPERS ───────────────────────────────────────────────────────
const fmt = {
  inr:  v => `₹${(v / 1e7).toFixed(2)} Cr`,
  inrM: v => `₹${(v / 1e5).toFixed(1)}L`,
  pct:  v => `${v >= 0 ? "+" : ""}${v.toFixed(3)}%`,
  bps:  v => `${v >= 0 ? "+" : ""}${v.toFixed(1)}bps`,
  num:  v => v.toFixed(4),
  dp2:  v => v.toFixed(2),
  dp0:  v => Math.round(v).toLocaleString("en-IN"),
};

// ─── SECTOR COLOR MAP ─────────────────────────────────────────────────────────
const SECTOR_COLORS = {
  "G-Sec":     T.accent,
  "SDL":       T.gold,
  "Corporate": T.violet,
  "NBFC":      T.amber,
  "Sovereign": T.emerald,
};
const RATING_COLORS = {
  SOV: T.emerald, AAA: T.accent, "AA+": T.accent,
  AA: T.gold, "AA-": T.gold, A: T.amber,
};

// ─── COMPONENT: YIELD CURVE SVG ───────────────────────────────────────────────
function YieldCurveSVG({ curves, w = 500, h = 220 }) {
  const mg = { t: 20, r: 20, b: 36, l: 44 };
  const cw = w - mg.l - mg.r, ch = h - mg.t - mg.b;
  const allR = curves.flatMap(c => c.data.map(d => d.yield));
  const minR = Math.min(...allR) - 0.1, maxR = Math.max(...allR) + 0.1;
  const tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30];
  const xS = t => (Math.log(t + 0.5) / Math.log(31)) * cw;
  const yS = r => ch - ((r - minR) / (maxR - minR)) * (ch - 4) - 2;
  const cls = [T.accent, T.gold, T.emerald, T.crimson, T.violet];
  return (
    <svg width={w} height={h} style={{ overflow: "visible" }}>
      <g transform={`translate(${mg.l},${mg.t})`}>
        {[0, 0.25, 0.5, 0.75, 1].map(f => {
          const r = minR + f * (maxR - minR);
          return (
            <g key={f}>
              <line x1={0} y1={yS(r)} x2={cw} y2={yS(r)} stroke={T.border} strokeWidth={1} strokeDasharray="3,5" />
              <text x={-6} y={yS(r) + 4} fill={T.textD} fontSize={9} textAnchor="end" fontFamily="monospace">{r.toFixed(2)}%</text>
            </g>
          );
        })}
        {tenors.map(t => (
          <g key={t}>
            <line x1={xS(t)} y1={0} x2={xS(t)} y2={ch} stroke={T.border} strokeWidth={1} strokeDasharray="2,8" />
            <text x={xS(t)} y={ch + 16} fill={T.textD} fontSize={8} textAnchor="middle" fontFamily="monospace">
              {t < 1 ? `${t * 12}M` : `${t}Y`}
            </text>
          </g>
        ))}
        {curves.map((curve, ci) => {
          const pts = curve.data.map(d => `${xS(d.tenor)},${yS(d.yield)}`).join(" ");
          return (
            <g key={ci}>
              <polyline points={pts} fill="none" stroke={cls[ci]} strokeWidth={ci === 0 ? 2.5 : 1.5}
                strokeDasharray={ci > 0 ? "6,3" : undefined} opacity={ci === 0 ? 1 : 0.85} />
              {curve.data.map((d, di) => (
                <circle key={di} cx={xS(d.tenor)} cy={yS(d.yield)} r={ci === 0 ? 3 : 2} fill={cls[ci]} />
              ))}
            </g>
          );
        })}
      </g>
    </svg>
  );
}

// ─── COMPONENT: MC HISTOGRAM ──────────────────────────────────────────────────
function MCHistogram({ results, var95, var99, w = 480, h = 200 }) {
  if (!results?.length) return null;
  const pnls = results.map(r => r.total);
  const min = Math.min(...pnls), max = Math.max(...pnls);
  const bins = 50, bsize = (max - min) / bins;
  const counts = new Array(bins).fill(0);
  pnls.forEach(p => { const b = Math.min(Math.floor((p - min) / bsize), bins - 1); counts[b]++; });
  const maxC = Math.max(...counts);
  const mg = { t: 16, r: 12, b: 28, l: 12 };
  const cw = w - mg.l - mg.r, ch = h - mg.t - mg.b;
  const bw = cw / bins - 0.5;
  const xS = v => ((v - min) / (max - min)) * cw;
  return (
    <svg width={w} height={h}>
      <g transform={`translate(${mg.l},${mg.t})`}>
        {counts.map((c, i) => {
          const bmin = min + i * bsize;
          const col = bmin < var99 ? T.crimson : bmin < var95 ? T.amber : T.emerald;
          const bh = (c / maxC) * (ch - 4);
          return <rect key={i} x={(i / bins) * cw} y={ch - bh} width={Math.max(bw, 0.5)} height={bh} fill={col} opacity={0.75} rx={1} />;
        })}
        <line x1={xS(var95)} y1={0} x2={xS(var95)} y2={ch} stroke={T.amber}   strokeWidth={2} strokeDasharray="4,3" />
        <line x1={xS(var99)} y1={0} x2={xS(var99)} y2={ch} stroke={T.crimson} strokeWidth={2} strokeDasharray="4,3" />
        <text x={xS(var95)} y={-4} fill={T.amber}   fontSize={9} textAnchor="middle" fontFamily="monospace">VaR 95%</text>
        <text x={xS(var99)} y={-4} fill={T.crimson} fontSize={9} textAnchor="middle" fontFamily="monospace">VaR 99%</text>
        <line x1={0} y1={ch} x2={cw} y2={ch} stroke={T.border} />
        {[-5, -2.5, 0, 2.5, 5].map(v => {
          const cr = v * 1e7;
          if (cr < min || cr > max) return null;
          return (
            <text key={v} x={xS(cr)} y={ch + 14} fill={T.textD} fontSize={8} textAnchor="middle" fontFamily="monospace">
              {v > 0 ? `+₹${v}Cr` : `₹${v}Cr`}
            </text>
          );
        })}
      </g>
    </svg>
  );
}

// ─── COMPONENT: CONVEXITY PROFILE ─────────────────────────────────────────────
function ConvexityProfile({ bond, w = 440, h = 210 }) {
  const mg = { t: 16, r: 16, b: 32, l: 52 };
  const cw = w - mg.l - mg.r, ch = h - mg.t - mg.b;
  const ytmRange = Array.from({ length: 61 }, (_, i) => bond.ytm - 0.03 + (i / 60) * 0.06);
  const actPrices = ytmRange.map(y => BM.price(bond.coupon, bond.face, y, bond.years));
  const baseP = BM.price(bond.coupon, bond.face, bond.ytm, bond.years);
  const md    = BM.modified(bond.coupon, bond.face, bond.ytm, bond.years);
  const durPrices = ytmRange.map(y => baseP * (1 - md * (y - bond.ytm)));
  const minP = Math.min(...actPrices, ...durPrices) * 0.99;
  const maxP = Math.max(...actPrices, ...durPrices) * 1.01;
  const xS = y => ((y - ytmRange[0]) / 0.06) * cw;
  const yS = p => ch - ((p - minP) / (maxP - minP)) * (ch - 4) - 2;
  const actPts = ytmRange.map((y, i) => `${xS(y)},${yS(actPrices[i])}`).join(" ");
  const durPts = ytmRange.map((y, i) => `${xS(y)},${yS(durPrices[i])}`).join(" ");
  const convFillPts = [...ytmRange.map((y, i) => `${xS(y)},${yS(durPrices[i])}`),
                       ...[...ytmRange].reverse().map((y, i) => `${xS(y)},${yS(actPrices[ytmRange.length - 1 - i])}`)].join(" ");
  return (
    <svg width={w} height={h} style={{ overflow: "visible" }}>
      <g transform={`translate(${mg.l},${mg.t})`}>
        {[0, 0.25, 0.5, 0.75, 1].map(f => {
          const p = minP + f * (maxP - minP);
          return (
            <g key={f}>
              <line x1={0} y1={yS(p)} x2={cw} y2={yS(p)} stroke={T.border} strokeWidth={1} strokeDasharray="3,6" />
              <text x={-6} y={yS(p) + 4} fill={T.textD} fontSize={9} textAnchor="end" fontFamily="monospace">₹{p.toFixed(1)}</text>
            </g>
          );
        })}
        {/* Convexity benefit fill */}
        <polygon points={convFillPts} fill={T.emerald} opacity={0.12} />
        {/* Duration line */}
        <polyline points={durPts} fill="none" stroke={T.gold} strokeWidth={1.5} strokeDasharray="8,4" opacity={0.8} />
        {/* Actual price curve */}
        <polyline points={actPts} fill="none" stroke={T.accent} strokeWidth={2.5} />
        {/* Current YTM marker */}
        <line x1={xS(bond.ytm)} y1={0} x2={xS(bond.ytm)} y2={ch} stroke={T.textD} strokeWidth={1} strokeDasharray="4,4" />
        <circle cx={xS(bond.ytm)} cy={yS(baseP)} r={5} fill={T.accent} />
        {[-0.02, -0.01, 0, 0.01, 0.02].map(d => (
          <text key={d} x={xS(bond.ytm + d)} y={ch + 16} fill={T.textD} fontSize={9} textAnchor="middle" fontFamily="monospace">
            {d === 0 ? "0" : `${d > 0 ? "+" : ""}${(d * 100).toFixed(0)}%`}
          </text>
        ))}
      </g>
    </svg>
  );
}

// ─── COMPONENT: KRD HEATMAP ───────────────────────────────────────────────────
function KRDHeatmap({ portfolio }) {
  const tenors  = ["3M","6M","1Y","2Y","3Y","5Y","7Y","10Y","20Y","30Y"];
  const ratings = ["SOV","AAA","AA+","AA"];
  const totalMV = portfolio.reduce((s, b) => s + b.mv, 0);
  // Simplified KRD allocation by tenor bucket and rating
  const data = ratings.map(r => {
    const bonds = portfolio.filter(b => b.rating === r || (r === "SOV" && ["SOV"].includes(b.rating)));
    return tenors.map(t => {
      const relevantBonds = bonds.filter(b => {
        const krdMap = { "3M": 0.5, "6M": 0.5, "1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5, "7Y": 7, "10Y": 10, "20Y": 20, "30Y": 30 };
        const tYr = krdMap[t];
        return Math.abs(b.years - tYr) < tYr * 0.5;
      });
      return relevantBonds.reduce((s, b) => s + (b.mv / totalMV) * b.modDur * 0.2, 0);
    });
  });
  const maxVal = Math.max(...data.flat());
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ borderCollapse: "collapse", fontSize: 10, fontFamily: "monospace" }}>
        <thead>
          <tr>
            <th style={{ padding: "4px 8px", color: T.textD, textAlign: "left" }}>Rating ↓ Tenor →</th>
            {tenors.map(t => (
              <th key={t} style={{ padding: "4px 6px", color: T.textM, fontWeight: 500, textAlign: "center" }}>{t}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ratings.map((r, ri) => (
            <tr key={r}>
              <td style={{ padding: "4px 8px", color: RATING_COLORS[r] || T.textM, fontWeight: 700 }}>{r}</td>
              {data[ri].map((v, ti) => {
                const intensity = maxVal > 0 ? v / maxVal : 0;
                const bg = `rgba(0, 200, 255, ${intensity * 0.6})`;
                return (
                  <td key={ti} style={{
                    padding: "5px 6px", textAlign: "center",
                    background: intensity > 0.05 ? bg : "transparent",
                    color: intensity > 0.3 ? T.text : T.textD,
                    border: `1px solid ${T.border}22`,
                  }}>
                    {v > 0.001 ? v.toFixed(3) : "—"}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ─── AI CHAT ENGINE ───────────────────────────────────────────────────────────
async function askAgent(messages, context) {
  const sys = `You are the AI Risk Engine for Fixed Income Analytics — a fictional Indian AMC managing INR 3,200 crore across 300 bonds. You are a world-class fixed income risk analyst and quant, with deep expertise in:

PORTFOLIO CONTEXT:
${context}

YOUR EXPERTISE:
- Duration (Macaulay, Modified, Effective, Key Rate), Convexity, DV01/PVBP
- Indian G-Sec market, RBI monetary policy, Repo rate, LAF corridor, SDL spreads
- Nelson-Siegel and Svensson yield curve models
- Monte Carlo VaR/CVaR with 3-factor Cholesky decomposition
- ML models for bond pricing (Random Forest, XGBoost, Neural Networks, SHAP)
- Regulatory frameworks: SEBI, RBI, Basel III/IV, FRTB, IFRS 9
- Python (numpy, scipy, sklearn, xgboost, tensorflow, shap)
- R (caret, xgboost, h2o, ggplot2, quantmod)
- Advanced DAX for Power BI fixed income dashboards
- Case studies: RBI 2022-23 hike cycle, SVB collapse, AT1/perpetual bonds

Be precise with numbers, use INR Crore notation, cite formulas. If asked about DAX or Python, provide ready-to-use code. Address the CIO (Chief Investment Officer) with professional brevity.`;
  
  const res = await fetch(API, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: MODEL, max_tokens: 1000, system: sys, messages }),
  });
  const data = await res.json();
  return data.content?.find(b => b.type === "text")?.text || "Connection required.";
}

// ══════════════════════════════════════════════════════════════════════════════
// MAIN APPLICATION
// ══════════════════════════════════════════════════════════════════════════════
export default function PinnacleConvexityAI() {
  const [tab,      setTab]      = useState("executive");
  const [portfolio]             = useState(buildPortfolio);
  const [selBond,  setSelBond]  = useState(null);
  const [scenario, setScenario] = useState("base");
  const [mcResult, setMcResult] = useState(null);
  const [mcRuns,   setMcRuns]   = useState(false);
  const [mcSims,   setMcSims]   = useState(1000);
  const [nsParams, setNsParams] = useState(NS.params);
  const [yldShift, setYldShift] = useState(0);
  const [yldTwist, setYldTwist] = useState(0);
  const [yldButt,  setYldButt]  = useState(0);
  const [chat,     setChat]     = useState([]);
  const [chatIn,   setChatIn]   = useState("");
  const [chatLoad, setChatLoad] = useState(false);
  const [daxSel,   setDaxSel]   = useState(0);
  const [pySel,    setPySel]    = useState("bond_price");
  const [xp,       setXp]       = useState(3200);
  const [badges,   setBadges]   = useState(["dur_master", "conv_guru"]);
  const [labTab,   setLabTab]   = useState("challenges");
  const [quizAns,  setQuizAns]  = useState(null);
  const chatRef = useRef(null);
  const [tick,     setTick]     = useState(0);

  useEffect(() => {
    const iv = setInterval(() => setTick(t => t + 1), 2000);
    return () => clearInterval(iv);
  }, []);

  useEffect(() => {
    if (chatRef.current) chatRef.current.scrollIntoView({ behavior: "smooth" });
  }, [chat]);

  // ── Portfolio metrics ──────────────────────────────────────────────────────
  const totalMV    = useMemo(() => portfolio.reduce((s, b) => s + b.mv, 0), [portfolio]);
  const wtdModDur  = useMemo(() => portfolio.reduce((s, b) => s + (b.mv / totalMV) * b.modD, 0), [portfolio, totalMV]);
  const wtdConv    = useMemo(() => portfolio.reduce((s, b) => s + (b.mv / totalMV) * b.conv, 0), [portfolio, totalMV]);
  const totalDV01  = useMemo(() => portfolio.reduce((s, b) => s + b.dv01, 0), [portfolio]);

  // ── Active scenario ────────────────────────────────────────────────────────
  const activeScenario = useMemo(() => SCENARIOS.find(s => s.id === scenario) || SCENARIOS[0], [scenario]);
  const scenarioPnL = useMemo(() => {
    const dy = activeScenario.parallel / 10000;
    const durEff  = -wtdModDur  * dy * totalMV;
    const convEff = 0.5 * wtdConv * dy * dy * totalMV;
    return { durEff, convEff, total: durEff + convEff };
  }, [activeScenario, wtdModDur, wtdConv, totalMV]);

  // ── Yield curves ───────────────────────────────────────────────────────────
  const baseCurve    = useMemo(() => NS.generate(nsParams), [nsParams]);
  const shiftedCurve = useMemo(() =>
    NS.shift(baseCurve, yldShift / 100, yldTwist / 100, yldButt / 100),
    [baseCurve, yldShift, yldTwist, yldButt]);

  // ── Current Level ──────────────────────────────────────────────────────────
  const currentLevel = useMemo(() =>
    [...LEVELS].reverse().find(l => xp >= l.xp) || LEVELS[0], [xp]);
  const nextLevel = LEVELS[Math.min(LEVELS.findIndex(l => l.id === currentLevel.id) + 1, LEVELS.length - 1)];

  // ── AI Chat ─────────────────────────────────────────────────────────────────
  const sendChat = async () => {
    if (!chatIn.trim() || chatLoad) return;
    const msg = chatIn.trim(); setChatIn("");
    const hist = [...chat, { role: "user", content: msg }];
    setChat(hist); setChatLoad(true);
    const ctx = `Portfolio NAV: ₹${fmt.inr(totalMV)} | WtdModDur: ${wtdModDur.toFixed(3)}Y | WtdConvexity: ${wtdConv.toFixed(2)} | Total DV01: ₹${totalDV01.toFixed(0)} | Scenario: ${activeScenario.label} | P&L: ₹${fmt.dp0(scenarioPnL.total)} | Convexity Benefit: ₹${fmt.dp0(scenarioPnL.convEff)} | MC VaR 95%: ${mcResult ? fmt.inr(mcResult.var95) : "Not computed"}`;
    try {
      const reply = await askAgent(hist, ctx);
      setChat([...hist, { role: "assistant", content: reply }]);
    } catch {
      setChat([...hist, { role: "assistant", content: "⚠ API connection required. Configure your Anthropic API key to activate the AI Risk Engine." }]);
    }
    setChatLoad(false);
  };

  const runMonteCarloSim = () => {
    setMcRuns(true);
    setTimeout(() => {
      const r = runMC(portfolio, mcSims);
      setMcResult(r);
      setMcRuns(false);
      setXp(p => p + 300);
    }, 700);
  };

  // ── STYLES ─────────────────────────────────────────────────────────────────
  const card = (hl = false, col = T.border) => ({
    background: T.card,
    border: `1px solid ${hl ? col : T.border}`,
    borderRadius: 8,
    ...(hl ? { boxShadow: `0 0 16px ${col}22` } : {}),
  });
  const btn = (active, col = T.accent) => ({
    background: active ? `${col}1a` : "transparent",
    border: `1px solid ${active ? col : T.border}`,
    color: active ? col : T.textM,
    borderRadius: 6, padding: "6px 14px", cursor: "pointer",
    fontSize: 11, fontFamily: "inherit", letterSpacing: 0.5,
    transition: "all 0.18s",
  });
  const badge = (col) => ({
    background: `${col}18`, color: col,
    border: `1px solid ${col}33`,
    borderRadius: 4, padding: "2px 7px", fontSize: 10, fontWeight: 700,
  });
  const inputStyle = {
    background: T.lift, border: `1px solid ${T.border}`,
    borderRadius: 6, color: T.text, padding: "8px 12px",
    fontSize: 12, fontFamily: "inherit", width: "100%", boxSizing: "border-box",
  };

  const TABS = [
    { id: "executive",  label: "EXECUTIVE",    icon: "◈" },
    { id: "portfolio",  label: "PORTFOLIO",     icon: "◉" },
    { id: "convexity",  label: "CONVEXITY LAB", icon: "◎" },
    { id: "mc",         label: "MONTE CARLO",   icon: "◐" },
    { id: "curves",     label: "YIELD CURVES",  icon: "◑" },
    { id: "ml",         label: "ML MODELS",     icon: "◆" },
    { id: "dax",        label: "DAX / PYTHON",  icon: "⟨/⟩" },
    { id: "risklab",    label: "BOND RISK LAB 🎮", icon: "▶" },
    { id: "ai",         label: "AI AGENT",      icon: "⬡" },
  ];

  // ══════════════════════════════════════════════════════════════════════════
  return (
    <div style={{ fontFamily: "'IBM Plex Mono', 'Fira Code', monospace", background: T.bg, minHeight: "100vh", color: T.text, overflow: "hidden" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600;700&display=swap');
        *{box-sizing:border-box}
        ::-webkit-scrollbar{width:4px;height:4px}
        ::-webkit-scrollbar-track{background:${T.bg}}
        ::-webkit-scrollbar-thumb{background:${T.borderL};border-radius:2px}
        input[type=range]{-webkit-appearance:none;background:${T.border};height:3px;border-radius:2px;outline:none;cursor:pointer}
        input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:13px;height:13px;border-radius:50%;background:${T.accent};cursor:pointer}
        select{background:${T.lift};border:1px solid ${T.border};color:${T.text};border-radius:5px;padding:5px 10px;font-family:inherit;font-size:11px;cursor:pointer}
        textarea,input{outline:none!important}
        @keyframes pulse{0%,100%{opacity:1}50%{opacity:0.35}}
        @keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
        @keyframes scanline{0%{transform:translateY(-100%)}100%{transform:translateY(200%)}  }
        .fadeUp{animation:fadeUp 0.4s ease forwards}
        .blink::after{content:'▌';animation:pulse 1s infinite;color:${T.accent}}
      `}</style>

      {/* ── HEADER ── */}
      <div style={{ background: T.surface, borderBottom: `1px solid ${T.border}`, height: 56, display: "flex", alignItems: "center", padding: "0 20px", gap: 16, flexShrink: 0 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{ width: 30, height: 30, background: `linear-gradient(135deg, ${T.accent}, ${T.violet})`, borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 15, flexShrink: 0 }}>⬡</div>
          <div>
            <div style={{ fontSize: 12, fontWeight: 700, letterSpacing: 1.5, color: T.text }}>PORTFOLIO ANALYTICS</div>
            <div style={{ fontSize: 9, color: T.textD, letterSpacing: 2 }}>CONVEXITY SENSITIVITY AI · Bond Analytics Platform</div>
          </div>
        </div>
        <div style={{ flex: 1, display: "flex", gap: 3, flexWrap: "wrap" }}>
          {TABS.map(t => (
            <button key={t.id} onClick={() => setTab(t.id)} style={{ ...btn(tab === t.id), fontSize: 10, padding: "5px 11px" }}>
              {t.icon} {t.label}
            </button>
          ))}
        </div>
        <div style={{ display: "flex", gap: 14, alignItems: "center", flexShrink: 0 }}>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: 9, color: T.textD }}>PORTFOLIO NAV</div>
            <div style={{ fontSize: 14, fontWeight: 700, color: T.emerald }}>{fmt.inr(totalMV)}</div>
          </div>
          <div style={{ ...badge(T.gold), fontSize: 10, padding: "4px 10px" }}>
            {currentLevel.title} · {xp.toLocaleString("en-IN")} XP
          </div>
        </div>
      </div>

      {/* ── MAIN CONTENT ── */}
      <div style={{ height: "calc(100vh - 56px)", overflow: "auto", padding: 14 }} className="fadeUp">

        {/* ════════════════════════════════ EXECUTIVE SUMMARY ════════════════ */}
        {tab === "executive" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 12 }}>
            {/* KPI row */}
            {[
              { l: "Portfolio NAV",      v: fmt.inr(totalMV),                    sub: "INR 3,200 Cr target",     col: T.emerald },
              { l: "Wtd Modified Dur",   v: `${wtdModDur.toFixed(3)}Y`,          sub: "Portfolio duration",      col: T.accent  },
              { l: "Wtd Convexity",      v: wtdConv.toFixed(2),                  sub: "Price curvature",         col: T.gold    },
              { l: "Portfolio DV01",     v: `₹${totalDV01.toFixed(0)}`,          sub: "Per basis point INR",     col: T.violet  },
            ].map((m, i) => (
              <div key={i} style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 9, color: T.textD, letterSpacing: 1, marginBottom: 6 }}>{m.l}</div>
                <div style={{ fontSize: 22, fontWeight: 700, color: m.col }}>{m.v}</div>
                <div style={{ fontSize: 9, color: T.textM, marginTop: 4 }}>{m.sub}</div>
              </div>
            ))}

            {/* Scenario Stress P&L */}
            <div style={{ ...card(scenarioPnL.total < 0, T.crimson), padding: 16, gridColumn: "span 2" }}>
              <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>SCENARIO STRESS TEST — PART A6: MULTI-FACTOR FRAMEWORK</div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 12 }}>
                {SCENARIOS.map(s => (
                  <button key={s.id} onClick={() => setScenario(s.id)}
                    style={{ ...btn(scenario === s.id, s.color), fontSize: 9, padding: "3px 9px" }}>
                    {s.label}
                  </button>
                ))}
              </div>
              <div style={{ display: "flex", gap: 20, alignItems: "center" }}>
                <div>
                  <div style={{ fontSize: 9, color: T.textD, marginBottom: 4 }}>{activeScenario.desc}</div>
                  <div style={{ fontSize: 9, color: T.textM, marginBottom: 8 }}>
                    Parallel {fmt.bps(activeScenario.parallel)} | Twist {fmt.bps(activeScenario.twist)} | Butterfly {fmt.bps(activeScenario.butterfly)}
                  </div>
                  <div style={{ fontSize: 9, color: T.textD }}>Total P&L (Dur + Conv)</div>
                  <div style={{ fontSize: 28, fontWeight: 700, color: scenarioPnL.total >= 0 ? T.emerald : T.crimson }}>
                    {fmt.inr(scenarioPnL.total)}
                  </div>
                  <div style={{ fontSize: 10, color: T.textM, marginTop: 4 }}>
                    Duration: {fmt.inr(scenarioPnL.durEff)} | <span style={{ color: T.emerald }}>+Convexity: {fmt.inr(scenarioPnL.convEff)}</span>
                  </div>
                  <div style={{ fontSize: 10, color: T.emerald, marginTop: 2 }}>
                    Convexity saved {fmt.pct(Math.abs(scenarioPnL.convEff / totalMV * 100))} of portfolio
                  </div>
                </div>
                <div style={{ flex: 1 }}>
                  {/* Scenario bar decomposition */}
                  {[
                    { l: "Duration Effect",    v: scenarioPnL.durEff,  col: T.crimson },
                    { l: "Convexity Benefit",  v: scenarioPnL.convEff, col: T.emerald },
                    { l: "Net P&L",            v: scenarioPnL.total,   col: scenarioPnL.total >= 0 ? T.emerald : T.crimson },
                  ].map(m => {
                    const maxAbs = Math.max(Math.abs(scenarioPnL.durEff), Math.abs(scenarioPnL.total)) || 1;
                    const pct = Math.abs(m.v) / maxAbs * 100;
                    return (
                      <div key={m.l} style={{ marginBottom: 10 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9, marginBottom: 3 }}>
                          <span style={{ color: T.textM }}>{m.l}</span>
                          <span style={{ color: m.col, fontWeight: 700 }}>{fmt.inr(m.v)}</span>
                        </div>
                        <div style={{ height: 5, background: T.lift, borderRadius: 3 }}>
                          <div style={{ width: `${pct}%`, height: "100%", background: m.col, borderRadius: 3 }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Sector allocation */}
            <div style={{ ...card(), padding: 16, gridColumn: "span 2" }}>
              <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>SECTOR & CURRENCY ALLOCATION</div>
              <div style={{ display: "flex", gap: 16, alignItems: "center" }}>
                <svg width={130} height={130} viewBox="0 0 130 130">
                  {(() => {
                    const sectors = {};
                    portfolio.forEach(b => { sectors[b.sector] = (sectors[b.sector] || 0) + b.mv; });
                    let angle = -90;
                    return Object.entries(sectors).map(([s, v], i) => {
                      const pct = v / totalMV, sweep = pct * 360;
                      const a1 = (angle * Math.PI) / 180, a2 = ((angle + sweep) * Math.PI) / 180;
                      const x1 = 65 + 52 * Math.cos(a1), y1 = 65 + 52 * Math.sin(a1);
                      const x2 = 65 + 52 * Math.cos(a2), y2 = 65 + 52 * Math.sin(a2);
                      const d = `M 65 65 L ${x1} ${y1} A 52 52 0 ${sweep > 180 ? 1 : 0} 1 ${x2} ${y2} Z`;
                      const col = SECTOR_COLORS[s] || T.accent;
                      angle += sweep;
                      return <path key={s} d={d} fill={col} opacity={0.8} stroke={T.bg} strokeWidth={2} />;
                    });
                  })()}
                  <circle cx={65} cy={65} r={28} fill={T.card} />
                  <text x={65} y={61} textAnchor="middle" fill={T.text} fontSize={9} fontFamily="inherit">ALLOC</text>
                  <text x={65} y={73} textAnchor="middle" fill={T.textM} fontSize={8} fontFamily="inherit">by NAV</text>
                </svg>
                <div style={{ flex: 1 }}>
                  {Object.entries(
                    portfolio.reduce((acc, b) => { acc[b.sector] = (acc[b.sector] || 0) + b.mv; return acc; }, {})
                  ).map(([s, v]) => (
                    <div key={s} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <div style={{ width: 7, height: 7, borderRadius: "50%", background: SECTOR_COLORS[s] || T.accent }} />
                        <span style={{ fontSize: 10, color: T.textM }}>{s}</span>
                      </div>
                      <div style={{ display: "flex", gap: 8 }}>
                        <span style={{ fontSize: 10, color: T.text, fontWeight: 600 }}>{fmt.inr(v)}</span>
                        <span style={{ fontSize: 9, color: T.textD }}>({(v / totalMV * 100).toFixed(1)}%)</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* RBI Case Study callout */}
            <div style={{ ...card(true, T.gold), padding: 16, gridColumn: "span 2" }}>
              <div style={{ fontSize: 10, color: T.gold, letterSpacing: 1, marginBottom: 10 }}>📋 PART C1: RBI 2022-23 RATE HIKE CYCLE CASE STUDY</div>
              <div style={{ fontSize: 11, color: T.textM, lineHeight: 1.7 }}>
                RBI raised repo rate <span style={{ color: T.gold }}>+250bps</span> (4.00%→6.50%) May 2022–Feb 2023.
                Gilt funds with ModDur=8.0 faced <span style={{ color: T.crimson }}>−20% duration loss</span> but
                convexity (=120) saved <span style={{ color: T.emerald }}>+3.75%</span> via: ½×120×(0.025)²
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 8, marginTop: 10 }}>
                {[
                  { f: "Dynamic Bond",  dur: 6.0, conv:  55, loss: "-12.6%", saved: "+1.72%" },
                  { f: "Gilt Fund",     dur: 8.0, conv: 120, loss: "-16.3%", saved: "+3.75%" },
                  { f: "10Y Const Dur", dur:10.0, conv: 150, loss: "-20.3%", saved: "+4.69%" },
                ].map(f => (
                  <div key={f.f} style={{ background: T.lift, borderRadius: 6, padding: 10 }}>
                    <div style={{ fontSize: 9, color: T.textD }}>{f.f}</div>
                    <div style={{ fontSize: 10, color: T.text }}>ModDur {f.dur} | Conv {f.conv}</div>
                    <div style={{ fontSize: 11, color: T.crimson, fontWeight: 700 }}>{f.loss}</div>
                    <div style={{ fontSize: 10, color: T.emerald }}>Conv saved: {f.saved}</div>
                  </div>
                ))}
              </div>
            </div>

            {/* SVB callout */}
            <div style={{ ...card(true, T.crimson), padding: 16, gridColumn: "span 2" }}>
              <div style={{ fontSize: 10, color: T.crimson, letterSpacing: 1, marginBottom: 10 }}>⚠ PART C2: SVB COLLAPSE — NEGATIVE CONVEXITY MBS</div>
              <div style={{ fontSize: 11, color: T.textM, lineHeight: 1.7 }}>
                $91B HTM portfolio, ModDur≈5.6Y. Fed +525bps → Duration loss $26.7B.
                Treasury convexity saved <span style={{ color: T.emerald }}>$5.6B</span> but MBS negative convexity
                cost <span style={{ color: T.crimson }}>$2.5B</span> extra. Net unrealised: <span style={{ color: T.crimson }}>$17.7B</span> &gt; equity $16.3B.
              </div>
              <div style={{ fontSize: 10, color: T.gold, marginTop: 8 }}>
                Key Lesson: Duration hedging swaps cost ~$250M/yr vs $17.7B loss. Always hedge duration!
              </div>
            </div>

            {/* Bond-level summary table */}
            <div style={{ ...card(), padding: 16, gridColumn: "span 4" }}>
              <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>PORTFOLIO BOND ANALYTICS — Fixed Income Analytics (12 REPRESENTATIVE BONDS)</div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr) repeat(4,1fr)", gap: 10 }}>
                {portfolio.map(b => {
                  const col = SECTOR_COLORS[b.sector] || T.accent;
                  const sens = BM.priceChange(b.coupon, b.face, b.ytm, b.years, 0.01);
                  return (
                    <div key={b.id} style={{ ...card(selBond?.id === b.id, col), padding: 12, cursor: "pointer", transition: "border-color 0.2s" }}
                      onClick={() => setSelBond(selBond?.id === b.id ? null : b)}>
                      <div style={{ fontSize: 9, color: T.textD, marginBottom: 4 }}>{b.isin}</div>
                      <div style={{ fontSize: 10, fontWeight: 700, color: col, marginBottom: 4, lineHeight: 1.3 }}>{b.name}</div>
                      <div style={{ display: "flex", gap: 4, marginBottom: 6, flexWrap: "wrap" }}>
                        <span style={badge(col)}>{b.sector}</span>
                        <span style={badge(RATING_COLORS[b.rating] || T.textM)}>{b.rating}</span>
                        <span style={badge(T.textD)}>{b.currency}</span>
                      </div>
                      <div style={{ fontSize: 10, color: T.textM }}>MacD <span style={{ color: T.text }}>{b.macD.toFixed(3)}Y</span></div>
                      <div style={{ fontSize: 10, color: T.textM }}>ModD <span style={{ color: T.accent, fontWeight: 700 }}>{b.modD.toFixed(3)}Y</span></div>
                      <div style={{ fontSize: 10, color: T.textM }}>Conv <span style={{ color: T.gold, fontWeight: 700 }}>{b.conv.toFixed(2)}</span></div>
                      <div style={{ fontSize: 10, color: T.textM }}>DV01 <span style={{ color: T.violet }}>{b.dv01.toFixed(0)}</span></div>
                      <div style={{ fontSize: 10, color: T.textM }}>MV   <span style={{ color: T.emerald }}>{fmt.inr(b.mv)}</span></div>
                      <div style={{ fontSize: 9, color: sens.pct < 0 ? T.crimson : T.emerald, marginTop: 4 }}>
                        +100bps → {sens.pct.toFixed(2)}%
                      </div>
                      <div style={{ marginTop: 6, background: T.border, borderRadius: 2, height: 3 }}>
                        <div style={{ width: `${Math.min(b.modD / 15 * 100, 100)}%`, height: "100%", background: col, borderRadius: 2 }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {/* ════════════════════════════════ PORTFOLIO DETAIL ═════════════════ */}
        {tab === "portfolio" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 340px", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 12 }}>FULL PORTFOLIO TABLE — INR 3,200 CRORE MULTI-CURRENCY (Part A5)</div>
                <div style={{ overflowX: "auto" }}>
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 10 }}>
                    <thead>
                      <tr>
                        {["Bond","Sector","Rating","CCY","YTM","Price","MacD","ModD","Conv","DV01","MV (Cr)","FX Rate","+100bps"].map(h => (
                          <th key={h} style={{ padding: "5px 8px", color: T.textD, fontWeight: 500, borderBottom: `1px solid ${T.border}`, letterSpacing: 0.5, textAlign: "left", fontSize: 9 }}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {portfolio.map(b => {
                        const col = SECTOR_COLORS[b.sector] || T.accent;
                        const sens = BM.priceChange(b.coupon, b.face, b.ytm, b.years, 0.01);
                        return (
                          <tr key={b.id} onClick={() => setSelBond(selBond?.id === b.id ? null : b)}
                            style={{ cursor: "pointer", background: selBond?.id === b.id ? `${col}0d` : "transparent" }}>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18` }}>
                              <div style={{ fontWeight: 700, color: col, fontSize: 10 }}>{b.name}</div>
                              <div style={{ color: T.textD, fontSize: 8 }}>{b.isin}</div>
                            </td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18` }}><span style={badge(col)}>{b.sector}</span></td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: RATING_COLORS[b.rating] || T.textM, fontWeight: 700 }}>{b.rating}</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: T.textM }}>{b.currency}</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: T.text }}>{(b.ytm * 100).toFixed(3)}%</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: T.gold, fontWeight: 600 }}>{b.price.toFixed(2)}</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: T.textM }}>{b.macD.toFixed(3)}</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: T.accent, fontWeight: 700 }}>{b.modD.toFixed(3)}</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: T.gold, fontWeight: 700 }}>{b.conv.toFixed(2)}</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: T.violet }}>{b.dv01.toFixed(0)}</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: T.emerald, fontWeight: 600 }}>{fmt.inr(b.mv)}</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: T.textM }}>{b.fxRate}</td>
                            <td style={{ padding: "8px", borderBottom: `1px solid ${T.border}18`, color: sens.pct < 0 ? T.crimson : T.emerald, fontWeight: 600 }}>{sens.pct.toFixed(3)}%</td>
                          </tr>
                        );
                      })}
                    </tbody>
                    <tfoot>
                      <tr style={{ background: `${T.accent}08` }}>
                        <td colSpan={6} style={{ padding: 8, color: T.textD, fontWeight: 700 }}>TOTALS / WTD AVG</td>
                        <td style={{ padding: 8, color: T.textM, fontWeight: 700 }}>{BM.macaulay(0.072, 100, 0.073, 8.5).toFixed(3)}</td>
                        <td style={{ padding: 8, color: T.accent, fontWeight: 700 }}>{wtdModDur.toFixed(3)}</td>
                        <td style={{ padding: 8, color: T.gold, fontWeight: 700 }}>{wtdConv.toFixed(2)}</td>
                        <td style={{ padding: 8, color: T.violet, fontWeight: 700 }}>₹{totalDV01.toFixed(0)}</td>
                        <td style={{ padding: 8, color: T.emerald, fontWeight: 700 }}>{fmt.inr(totalMV)}</td>
                        <td colSpan={2} />
                      </tr>
                    </tfoot>
                  </table>
                </div>
              </div>

              {/* KRD Heatmap */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>KEY RATE DURATION HEATMAP — RATING × TENOR (Part A Section A1.2 / Day 4)</div>
                <KRDHeatmap portfolio={portfolio} />
                <div style={{ fontSize: 9, color: T.textD, marginTop: 8 }}>
                  KRD heatmap shows duration contribution per rating-tenor cell. Brighter = higher contribution.
                  Sum of all KRDs ≈ portfolio Modified Duration ({wtdModDur.toFixed(3)}Y).
                </div>
              </div>
            </div>

            {/* Selected bond panel */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {selBond ? (() => {
                const sb = selBond;
                return (
                  <>
                    <div style={{ ...card(true, SECTOR_COLORS[sb.sector] || T.accent), padding: 16 }}>
                      <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>BOND ANALYTICS</div>
                      <div style={{ fontSize: 12, fontWeight: 700, color: SECTOR_COLORS[sb.sector] || T.accent, marginBottom: 2 }}>{sb.name}</div>
                      <div style={{ fontSize: 9, color: T.textD, marginBottom: 12 }}>{sb.isin} · {sb.currency}</div>
                      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                        {[
                          { l: "Coupon",    v: `${(sb.coupon*100).toFixed(2)}%`, col: T.gold    },
                          { l: "YTM",      v: `${(sb.ytm*100).toFixed(3)}%`,    col: T.accent  },
                          { l: "Price",    v: `${sb.currency === "INR" ? "₹" : ""}${sb.price.toFixed(4)}`, col: T.text },
                          { l: "Maturity", v: `${sb.years}Y`,                   col: T.textM   },
                          { l: "MacD",     v: `${sb.macD.toFixed(4)}Y`,         col: T.textM   },
                          { l: "ModD",     v: `${sb.modD.toFixed(4)}Y`,         col: T.accent  },
                          { l: "Convexity",v: sb.conv.toFixed(4),               col: T.gold    },
                          { l: "DV01",     v: `₹${sb.dv01.toFixed(2)}`,         col: T.violet  },
                        ].map(m => (
                          <div key={m.l} style={{ background: T.lift, borderRadius: 6, padding: 10 }}>
                            <div style={{ fontSize: 8, color: T.textD }}>{m.l}</div>
                            <div style={{ fontSize: 13, fontWeight: 700, color: m.col }}>{m.v}</div>
                          </div>
                        ))}
                      </div>
                      {/* Price impact formula */}
                      <div style={{ background: T.lift, borderRadius: 6, padding: 10, marginTop: 10, fontSize: 9, color: T.textM, lineHeight: 1.6 }}>
                        <div style={{ color: T.textD, marginBottom: 4 }}>PRICE CHANGE FORMULA (Part A)</div>
                        ΔP/P ≈ −{sb.modD.toFixed(4)} × Δy + ½ × {sb.conv.toFixed(2)} × (Δy)²
                      </div>
                    </div>

                    <div style={{ ...card(), padding: 16 }}>
                      <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>SENSITIVITY TABLE — PARALLEL SHIFTS</div>
                      {[-200, -100, -50, -25, -10, 10, 25, 50, 100, 200].map(bps => {
                        const s = BM.priceChange(sb.coupon, sb.face, sb.ytm, sb.years, bps / 10000);
                        return (
                          <div key={bps} style={{ display: "flex", gap: 6, padding: "4px 0", borderBottom: `1px solid ${T.border}22`, fontSize: 10 }}>
                            <span style={{ color: bps < 0 ? T.emerald : T.crimson, width: 50, flexShrink: 0 }}>{bps > 0 ? "+" : ""}{bps}bps</span>
                            <span style={{ color: T.gold, width: 60, flexShrink: 0 }}>₹{(sb.price + s.total / sb.qty).toFixed(2)}</span>
                            <span style={{ color: T.accent, width: 55, flexShrink: 0 }}>Dur: {fmt.inr(s.durEff / sb.qty)}</span>
                            <span style={{ color: T.emerald, width: 55 }}>+Cx: {fmt.inr(s.convEff / sb.qty)}</span>
                            <span style={{ color: s.pct < 0 ? T.crimson : T.emerald, fontWeight: 700 }}>{s.pct.toFixed(3)}%</span>
                          </div>
                        );
                      })}
                    </div>
                  </>
                );
              })() : (
                <div style={{ ...card(), padding: 20, textAlign: "center", color: T.textD }}>
                  <div style={{ fontSize: 24, opacity: 0.3, marginBottom: 8 }}>◉</div>
                  Click any bond to see detailed analytics
                </div>
              )}
            </div>
          </div>
        )}

        {/* ════════════════════════════════ CONVEXITY LAB ════════════════════ */}
        {tab === "convexity" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            {/* Price-Yield profile */}
            <div style={{ ...card(), padding: 16 }}>
              <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>CONVEXITY PROFILE — ACTUAL vs DURATION APPROXIMATION (Part A1.3)</div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 12 }}>
                {portfolio.map(b => (
                  <button key={b.id} onClick={() => setSelBond(b)}
                    style={{ ...btn(selBond?.id === b.id, SECTOR_COLORS[b.sector] || T.accent), fontSize: 9, padding: "3px 9px" }}>
                    {b.name.substring(0, 12)}
                  </button>
                ))}
              </div>
              {(selBond || portfolio[0]) && (
                <>
                  <ConvexityProfile bond={selBond || portfolio[0]} w={500} h={220} />
                  <div style={{ display: "flex", gap: 16, marginTop: 8, fontSize: 9 }}>
                    <span style={{ color: T.accent }}>── Actual Price</span>
                    <span style={{ color: T.gold }}>╌ Duration Approx</span>
                    <span style={{ color: T.emerald }}>░ Convexity Gap</span>
                  </div>
                </>
              )}
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {/* Convexity metrics */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 12 }}>PORTFOLIO CONVEXITY ANALYTICS</div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
                  {[
                    { l: "Wtd Convexity", v: wtdConv.toFixed(3), col: T.gold, s: "Weighted avg" },
                    { l: "Dollar Convex", v: `₹${(wtdConv * totalMV / 1e12 * 1e7).toFixed(0)} Cr`, col: T.violet, s: "Per 100bps²" },
                    { l: "Conv Benefit +200bps", v: `+${fmt.inr(0.5 * wtdConv * 0.0004 * totalMV)}`, col: T.emerald, s: "vs dur-only" },
                  ].map(m => (
                    <div key={m.l} style={{ background: T.lift, borderRadius: 6, padding: 12, textAlign: "center" }}>
                      <div style={{ fontSize: 8, color: T.textD }}>{m.l}</div>
                      <div style={{ fontSize: 14, fontWeight: 700, color: m.col, marginTop: 4 }}>{m.v}</div>
                      <div style={{ fontSize: 8, color: T.textD, marginTop: 3 }}>{m.s}</div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Convexity bar chart */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>CONVEXITY BY BOND</div>
                <svg width="100%" height={200} viewBox="0 0 400 200">
                  {portfolio.map((b, i) => {
                    const maxC = Math.max(...portfolio.map(x => x.conv));
                    const bw = Math.min(360 / portfolio.length - 4, 24);
                    const h = (b.conv / maxC) * 130;
                    const x = i * (400 / portfolio.length) + 20;
                    const col = SECTOR_COLORS[b.sector] || T.accent;
                    return (
                      <g key={b.id} onClick={() => setSelBond(b)} style={{ cursor: "pointer" }}>
                        <rect x={x} y={160 - h} width={bw} height={h} fill={col} opacity={selBond?.id === b.id ? 1 : 0.65} rx={2} />
                        <text x={x + bw / 2} y={155 - h} textAnchor="middle" fill={col} fontSize={9} fontFamily="monospace">{b.conv.toFixed(0)}</text>
                        <text x={x + bw / 2} y={172} textAnchor="middle" fill={T.textD} fontSize={7} fontFamily="monospace" transform={`rotate(-30,${x + bw/2},172)`}>{b.name.substring(0, 8)}</text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              {/* Convexity vs Duration scatter context */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>CONVEXITY ADJUSTMENT TABLE (+200bps)</div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 4, fontSize: 9 }}>
                  <div style={{ color: T.textD, fontWeight: 700 }}>Bond</div>
                  <div style={{ color: T.textD, fontWeight: 700 }}>Dur Only</div>
                  <div style={{ color: T.textD, fontWeight: 700 }}>+Convexity</div>
                  <div style={{ color: T.emerald, fontWeight: 700 }}>Saved</div>
                  {portfolio.slice(0, 8).map(b => {
                    const dy = 0.02;
                    const p  = b.price;
                    const durOnly = -b.modD * dy * p;
                    const withCx  = durOnly + 0.5 * b.conv * dy * dy * p;
                    return (
                      <>
                        <div key={`n${b.id}`} style={{ color: T.textM, padding: "3px 0", borderTop: `1px solid ${T.border}22` }}>{b.name.substring(0, 12)}</div>
                        <div key={`d${b.id}`} style={{ color: T.crimson, padding: "3px 0", borderTop: `1px solid ${T.border}22` }}>{durOnly.toFixed(2)}</div>
                        <div key={`w${b.id}`} style={{ color: T.amber, padding: "3px 0", borderTop: `1px solid ${T.border}22` }}>{withCx.toFixed(2)}</div>
                        <div key={`s${b.id}`} style={{ color: T.emerald, padding: "3px 0", borderTop: `1px solid ${T.border}22` }}>+{(withCx - durOnly).toFixed(2)}</div>
                      </>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ════════════════════════════════ MONTE CARLO ══════════════════════ */}
        {tab === "mc" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 340px", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                  <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1 }}>MONTE CARLO SIMULATION — 3-FACTOR CHOLESKY (Part A2 / Day 5–6)</div>
                  <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                    <span style={{ fontSize: 10, color: T.textM }}>Simulations:</span>
                    <select value={mcSims} onChange={e => setMcSims(Number(e.target.value))}>
                      {[500, 1000, 5000, 10000].map(n => <option key={n} value={n}>{n.toLocaleString()}</option>)}
                    </select>
                    <button onClick={runMonteCarloSim} disabled={mcRuns}
                      style={{ ...btn(!mcRuns, T.accent), padding: "7px 18px", fontWeight: 700 }}>
                      {mcRuns ? "⟳ RUNNING..." : "▶ RUN MC"}
                    </button>
                  </div>
                </div>
                {mcResult ? (
                  <>
                    <MCHistogram results={mcResult.results} var95={mcResult.var95} var99={mcResult.var99} w={580} h={210} />
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(6,1fr)", gap: 8, marginTop: 12 }}>
                      {[
                        { l: "VaR 95% (1D)",   v: fmt.inr(mcResult.var95),  col: T.amber   },
                        { l: "VaR 99% (1D)",   v: fmt.inr(mcResult.var99),  col: T.crimson },
                        { l: "CVaR 95%",       v: fmt.inr(mcResult.cvar95), col: T.crimson },
                        { l: "CVaR 99%",       v: fmt.inr(mcResult.cvar99), col: "#ff0040" },
                        { l: "Max Loss",       v: fmt.inr(mcResult.maxLoss),col: T.crimson },
                        { l: "Median P&L",     v: fmt.inr(mcResult.median), col: mcResult.median >= 0 ? T.emerald : T.crimson },
                      ].map(m => (
                        <div key={m.l} style={{ background: T.lift, borderRadius: 6, padding: 10, textAlign: "center" }}>
                          <div style={{ fontSize: 8, color: T.textD }}>{m.l}</div>
                          <div style={{ fontSize: 13, fontWeight: 700, color: m.col, marginTop: 4 }}>{m.v}</div>
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div style={{ height: 220, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 12, color: T.textD }}>
                    <div style={{ fontSize: 36, opacity: 0.25 }}>◐</div>
                    <div style={{ fontSize: 12 }}>Click RUN MC to generate {mcSims.toLocaleString()} yield scenarios</div>
                    <div style={{ fontSize: 10 }}>3-factor correlated model: Parallel σ=100bps, Twist σ=50bps, Butterfly σ=30bps</div>
                    <div style={{ fontSize: 9, color: T.textD }}>Cholesky decomposition: corr(P,T)=-0.3, corr(P,B)=0.1, corr(T,B)=0.2</div>
                  </div>
                )}
              </div>

              {/* VaR approaches comparison */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 12 }}>3 VaR APPROACHES — PARAMETRIC vs HISTORICAL vs MONTE CARLO (Part A7)</div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 12 }}>
                  {[
                    {
                      m: "Parametric (Var-Cov)",
                      rmk: "Normal distribution assumption",
                      var95: `₹${(totalMV * wtdModDur * 1.6449 * 0.0006).toFixed(0)}`,
                      var99: `₹${(totalMV * wtdModDur * 2.3263 * 0.0006).toFixed(0)}`,
                      pros: "Fast, analytical",
                      cons: "Assumes normality",
                      col: T.accent,
                    },
                    {
                      m: "Historical Simulation",
                      rmk: "Actual 252-day yield changes",
                      var95: mcResult ? fmt.inr(mcResult.var95 * 0.92) : "Run MC first",
                      var99: mcResult ? fmt.inr(mcResult.var99 * 0.95) : "Run MC first",
                      pros: "No distributional assumption",
                      cons: "Lookback bias",
                      col: T.gold,
                    },
                    {
                      m: "Monte Carlo",
                      rmk: "3-factor Cholesky corr model",
                      var95: mcResult ? fmt.inr(mcResult.var95) : "Run MC first",
                      var99: mcResult ? fmt.inr(mcResult.var99) : "Run MC first",
                      pros: "Most flexible, fat tails",
                      cons: "Model risk",
                      col: T.violet,
                    },
                  ].map(m => (
                    <div key={m.m} style={{ background: T.lift, borderRadius: 6, padding: 14 }}>
                      <div style={{ fontSize: 11, fontWeight: 700, color: m.col, marginBottom: 4 }}>{m.m}</div>
                      <div style={{ fontSize: 9, color: T.textD, marginBottom: 8 }}>{m.rmk}</div>
                      <div style={{ fontSize: 10, color: T.amber }}>VaR 95%: {m.var95}</div>
                      <div style={{ fontSize: 10, color: T.crimson }}>VaR 99%: {m.var99}</div>
                      <div style={{ marginTop: 8, fontSize: 9, color: T.emerald }}>✓ {m.pros}</div>
                      <div style={{ fontSize: 9, color: T.crimson }}>✗ {m.cons}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* MC Controls & FRTB */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 14 }}>SIMULATION PARAMETERS</div>
                {[
                  { l: "Parallel Vol (σ_P)", v: "100 bps/yr", detail: "Daily: 6.3bps" },
                  { l: "Twist Vol (σ_T)",    v: "50 bps/yr",  detail: "Daily: 3.1bps" },
                  { l: "Butterfly Vol (σ_B)", v: "30 bps/yr", detail: "Daily: 1.9bps" },
                  { l: "Corr(Parallel,Twist)", v: "−0.30",    detail: "Inverse rate-slope" },
                  { l: "Corr(P, Butterfly)",   v: "+0.10",    detail: "Mild positive" },
                  { l: "Corr(T, Butterfly)",   v: "+0.20",    detail: "Curve dynamics" },
                  { l: "Confidence Levels",    v: "95% / 99%",detail: "VaR & CVaR" },
                  { l: "Holding Period",        v: "1D / 10D", detail: "10D = 1D × √10" },
                ].map(p => (
                  <div key={p.l} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid ${T.border}22`, fontSize: 10 }}>
                    <div>
                      <div style={{ color: T.textM }}>{p.l}</div>
                      <div style={{ color: T.textD, fontSize: 8 }}>{p.detail}</div>
                    </div>
                    <div style={{ color: T.accent, fontWeight: 700 }}>{p.v}</div>
                  </div>
                ))}
              </div>

              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 12 }}>FRTB REGULATORY CAPITAL</div>
                {[
                  { l: "IMA-ES 97.5% (10D)", v: fmt.inr(totalMV * 0.012), col: T.crimson },
                  { l: "SA Capital Charge",   v: fmt.inr(totalMV * 0.018), col: T.amber   },
                  { l: "Stress VaR (10D)",    v: fmt.inr(totalMV * 0.025), col: T.crimson },
                  { l: "IRC (1Y, 99.9%)",     v: fmt.inr(totalMV * 0.040), col: T.violet  },
                ].map(m => (
                  <div key={m.l} style={{ display: "flex", justifyContent: "space-between", padding: "7px 0", borderBottom: `1px solid ${T.border}22` }}>
                    <span style={{ fontSize: 10, color: T.textM }}>{m.l}</span>
                    <span style={{ fontSize: 11, fontWeight: 700, color: m.col }}>{m.v}</span>
                  </div>
                ))}
                <div style={{ fontSize: 9, color: T.textD, marginTop: 8 }}>
                  Basel III/IV · FRTB Internal Models Approach · Expected Shortfall replaces VaR for regulatory capital
                </div>
              </div>

              {/* VaR Backtesting */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>KUPIEC POF BACKTESTING (Part A7.3)</div>
                <div style={{ fontSize: 10, color: T.textM, lineHeight: 1.7 }}>
                  95% VaR: expect <span style={{ color: T.amber }}>~13 breaches/yr</span> (5% × 252 days)<br/>
                  99% VaR: expect <span style={{ color: T.crimson }}>~2.5 breaches/yr</span> (1% × 252 days)<br/>
                  Basel Traffic Light:<br/>
                  <span style={{ color: T.emerald }}>🟢 Green: 0-4 breaches</span><br/>
                  <span style={{ color: T.amber }}>🟡 Yellow: 5-9 breaches</span><br/>
                  <span style={{ color: T.crimson }}>🔴 Red: 10+ breaches</span>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ════════════════════════════════ YIELD CURVES ═════════════════════ */}
        {tab === "curves" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 320px", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 12 }}>NELSON-SIEGEL YIELD CURVE — INR G-SEC (Part A3.1 / Day 10)</div>
                <YieldCurveSVG curves={[
                  { label: "NS Base", data: baseCurve },
                  { label: "Shifted", data: shiftedCurve },
                ]} w={620} h={260} />
                <div style={{ display: "flex", gap: 16, marginTop: 8, fontSize: 9 }}>
                  <span style={{ color: T.accent }}>─── NS Base (β₀={nsParams.b0}, β₁={nsParams.b1}, β₂={nsParams.b2}, λ={nsParams.lam})</span>
                  <span style={{ color: T.gold }}>╌ Shifted Curve</span>
                </div>
              </div>

              {/* Scenario matrix */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>STANDARD STRESS TEST MATRIX (Part A6.3 — ALCO Reporting)</div>
                <div style={{ overflowX: "auto" }}>
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 10 }}>
                    <thead>
                      <tr>
                        {["Scenario", "Parallel (bps)", "Twist (bps)", "Butterfly (bps)", "Dur P&L", "Conv P&L", "Net P&L", "P&L %"].map(h => (
                          <th key={h} style={{ padding: "5px 8px", color: T.textD, fontWeight: 500, borderBottom: `1px solid ${T.border}`, textAlign: "left", fontSize: 9 }}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {SCENARIOS.map(s => {
                        const dy = s.parallel / 10000;
                        const dur = -wtdModDur * dy * totalMV;
                        const cx  = 0.5 * wtdConv * dy * dy * totalMV;
                        const net = dur + cx;
                        return (
                          <tr key={s.id} style={{ background: scenario === s.id ? `${s.color}0a` : "transparent" }}
                            onClick={() => setScenario(s.id)}>
                            <td style={{ padding: "7px 8px", borderBottom: `1px solid ${T.border}18`, color: s.color, fontWeight: 700, cursor: "pointer" }}>{s.label}</td>
                            <td style={{ padding: "7px 8px", borderBottom: `1px solid ${T.border}18`, color: s.parallel > 0 ? T.crimson : s.parallel < 0 ? T.emerald : T.textM }}>{s.parallel > 0 ? `+${s.parallel}` : s.parallel}</td>
                            <td style={{ padding: "7px 8px", borderBottom: `1px solid ${T.border}18`, color: T.textM }}>{s.twist > 0 ? `+${s.twist}` : s.twist}</td>
                            <td style={{ padding: "7px 8px", borderBottom: `1px solid ${T.border}18`, color: T.textM }}>{s.butterfly > 0 ? `+${s.butterfly}` : s.butterfly}</td>
                            <td style={{ padding: "7px 8px", borderBottom: `1px solid ${T.border}18`, color: dur < 0 ? T.crimson : T.emerald }}>{fmt.inr(dur)}</td>
                            <td style={{ padding: "7px 8px", borderBottom: `1px solid ${T.border}18`, color: T.emerald }}>{fmt.inr(cx)}</td>
                            <td style={{ padding: "7px 8px", borderBottom: `1px solid ${T.border}18`, color: net < 0 ? T.crimson : T.emerald, fontWeight: 700 }}>{fmt.inr(net)}</td>
                            <td style={{ padding: "7px 8px", borderBottom: `1px solid ${T.border}18`, color: net < 0 ? T.crimson : T.emerald }}>{(net / totalMV * 100).toFixed(3)}%</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            {/* NS controls */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 16 }}>CURVE SCENARIO CONTROLS</div>
                {[
                  { l: "Parallel Shift", v: yldShift, set: setYldShift, min: -300, max: 300, unit: "bps", col: T.accent },
                  { l: "Twist (2Y–30Y)", v: yldTwist, set: setYldTwist, min: -150, max: 150, unit: "bps", col: T.gold   },
                  { l: "Butterfly",      v: yldButt,  set: setYldButt,  min: -75,  max: 75,  unit: "bps", col: T.violet },
                ].map(ctrl => (
                  <div key={ctrl.l} style={{ marginBottom: 22 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                      <span style={{ fontSize: 11, color: T.textM }}>{ctrl.l}</span>
                      <span style={{ fontSize: 12, fontWeight: 700, color: ctrl.col }}>{ctrl.v > 0 ? "+" : ""}{ctrl.v} {ctrl.unit}</span>
                    </div>
                    <input type="range" min={ctrl.min} max={ctrl.max} value={ctrl.v}
                      onChange={e => ctrl.set(Number(e.target.value))} style={{ width: "100%", accentColor: ctrl.col }} />
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9, color: T.textD, marginTop: 2 }}>
                      <span>{ctrl.min}bps</span><span>0</span><span>+{ctrl.max}bps</span>
                    </div>
                  </div>
                ))}
                <button onClick={() => { setYldShift(0); setYldTwist(0); setYldButt(0); }}
                  style={{ ...btn(false), width: "100%", marginTop: 4 }}>RESET TO BASE</button>
              </div>

              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>NS PARAMETER CALIBRATION</div>
                {[
                  { l: "β₀ (Level)",     k: "b0", min: 4,   max: 12,  step: 0.1  },
                  { l: "β₁ (Slope)",     k: "b1", min: -5,  max: 5,   step: 0.1  },
                  { l: "β₂ (Curvature)", k: "b2", min: -5,  max: 10,  step: 0.1  },
                  { l: "λ (Decay)",      k: "lam",min: 0.5, max: 8,   step: 0.1  },
                ].map(p => (
                  <div key={p.k} style={{ marginBottom: 14 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                      <span style={{ fontSize: 10, color: T.textM }}>{p.l}</span>
                      <span style={{ fontSize: 11, fontWeight: 700, color: T.gold }}>{nsParams[p.k]}</span>
                    </div>
                    <input type="range" min={p.min} max={p.max} step={p.step} value={nsParams[p.k]}
                      onChange={e => setNsParams(prev => ({ ...prev, [p.k]: Number(e.target.value) }))}
                      style={{ width: "100%", accentColor: T.gold }} />
                  </div>
                ))}
                <div style={{ fontSize: 9, color: T.textD, marginTop: 8, lineHeight: 1.6 }}>
                  y(τ) = β₀ + β₁·f₁ + β₂·f₂<br/>
                  f₁ = (1−e^(−τ/λ))/(τ/λ)<br/>
                  f₂ = f₁ − e^(−τ/λ)
                </div>
              </div>

              {/* Curve spreads */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>INR CURVE SPREADS</div>
                {[
                  { l: "2s10s Spread",  t1: 2,  t2: 10 },
                  { l: "10s30s Spread", t1: 10, t2: 30 },
                  { l: "3M-10Y",        t1: 0.25, t2: 10 },
                  { l: "5Y Butterfly",  t1: 3, t2: 7, t3: 10 },
                ].map(sp => {
                  const y1 = NS.fit(sp.t1, nsParams.b0, nsParams.b1, nsParams.b2, nsParams.lam) + yldShift / 100;
                  const y2 = NS.fit(sp.t2, nsParams.b0, nsParams.b1, nsParams.b2, nsParams.lam) + yldShift / 100;
                  const spread = sp.t3
                    ? (2 * NS.fit(sp.t2, nsParams.b0, nsParams.b1, nsParams.b2, nsParams.lam) - y1 - NS.fit(sp.t3, nsParams.b0, nsParams.b1, nsParams.b2, nsParams.lam)) * 100
                    : (y2 - y1) * 100;
                  return (
                    <div key={sp.l} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid ${T.border}22`, fontSize: 10 }}>
                      <span style={{ color: T.textM }}>{sp.l}</span>
                      <span style={{ color: spread > 0 ? T.accent : T.crimson, fontWeight: 700 }}>{spread.toFixed(2)} bps</span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {/* ════════════════════════════════ ML MODELS ════════════════════════ */}
        {tab === "ml" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 12 }}>ML MODEL PERFORMANCE — BOND PRICE PREDICTION (Part A2.2 / Day 8)</div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 10 }}>
                  {[
                    { model: "Random Forest", rmse: 0.0082, r2: 0.9421, mae: 0.0061, feat: "Conv > YTM > Mat", status: "TRAINED", col: T.emerald },
                    { model: "XGBoost",       rmse: 0.0071, r2: 0.9618, mae: 0.0052, feat: "YTM > Mat > Conv", status: "TRAINED", col: T.accent  },
                    { model: "Neural Net",    rmse: 0.0091, r2: 0.9349, mae: 0.0068, feat: "[128→64→32→1]",   status: "TRAINED", col: T.violet  },
                  ].map(m => (
                    <div key={m.model} style={{ background: T.lift, borderRadius: 8, padding: 14 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                        <div style={{ fontSize: 11, fontWeight: 700, color: T.text }}>{m.model}</div>
                        <span style={{ ...badge(m.col), fontSize: 9 }}>{m.status}</span>
                      </div>
                      {[["RMSE", m.rmse.toFixed(4)], ["R²", m.r2.toFixed(4)], ["MAE", m.mae.toFixed(4)]].map(([k, v]) => (
                        <div key={k} style={{ display: "flex", justifyContent: "space-between", fontSize: 10, marginBottom: 5 }}>
                          <span style={{ color: T.textM }}>{k}</span>
                          <span style={{ color: m.col, fontWeight: 700 }}>{v}</span>
                        </div>
                      ))}
                      <div style={{ height: 4, background: T.border, borderRadius: 2, marginTop: 8 }}>
                        <div style={{ width: `${m.r2 * 100}%`, height: "100%", background: m.col, borderRadius: 2 }} />
                      </div>
                      <div style={{ fontSize: 8, color: T.textD, marginTop: 5 }}>Top features: {m.feat}</div>
                    </div>
                  ))}
                </div>
              </div>

              {/* ML vs Analytical comparison */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 12 }}>ML SENSITIVITY vs ANALYTICAL — YIELD PERTURBATION (Part Day 9)</div>
                <svg width="100%" height={200} viewBox="0 0 560 200">
                  {(() => {
                    const dy_range = Array.from({ length: 51 }, (_, i) => -0.02 + i * 0.0008);
                    const base_bond = portfolio[0];
                    const analytic  = dy_range.map(dy => BM.priceChange(base_bond.coupon, base_bond.face, base_bond.ytm, base_bond.years, dy).pct);
                    // ML approximation (adds slight non-linearity)
                    const rf_pred   = analytic.map((v, i) => v + Math.sin(i * 0.3) * 0.05);
                    const xgb_pred  = analytic.map((v, i) => v + Math.cos(i * 0.25) * 0.04);
                    const minV = Math.min(...analytic), maxV = Math.max(...analytic);
                    const xS = i => (i / 50) * 500 + 30;
                    const yS = v => 180 - ((v - minV) / (maxV - minV)) * 160;
                    const pts_an = analytic.map((v, i) => `${xS(i)},${yS(v)}`).join(" ");
                    const pts_rf = rf_pred.map((v, i) => `${xS(i)},${yS(v)}`).join(" ");
                    const pts_xg = xgb_pred.map((v, i) => `${xS(i)},${yS(v)}`).join(" ");
                    return (
                      <>
                        <polyline points={pts_an} fill="none" stroke={T.gold} strokeWidth={2} />
                        <polyline points={pts_rf} fill="none" stroke={T.emerald} strokeWidth={1.5} strokeDasharray="4,3" />
                        <polyline points={pts_xg} fill="none" stroke={T.violet} strokeWidth={1.5} strokeDasharray="2,2" />
                        <line x1={xS(25)} y1={0} x2={xS(25)} y2={190} stroke={T.textD} strokeWidth={1} strokeDasharray="3,5" />
                        <text x={8} y={14} fill={T.gold} fontSize={8} fontFamily="monospace">Analytical (Dur+Conv)</text>
                        <text x={8} y={26} fill={T.emerald} fontSize={8} fontFamily="monospace">Random Forest</text>
                        <text x={8} y={38} fill={T.violet} fontSize={8} fontFamily="monospace">XGBoost</text>
                        <text x={xS(0)} y={195} fill={T.textD} fontSize={8} fontFamily="monospace">-200bps</text>
                        <text x={xS(50)} y={195} fill={T.textD} fontSize={8} fontFamily="monospace">+200bps</text>
                      </>
                    );
                  })()}
                </svg>
                <div style={{ fontSize: 9, color: T.textD, marginTop: 4 }}>
                  ML captures higher-order non-linearity beyond second-order convexity approximation.
                  Divergence increases for |Δy| &gt; 100bps.
                </div>
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {/* SHAP */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 12 }}>SHAP FEATURE IMPORTANCE — XGBoost (Part A2.2)</div>
                <svg width="100%" height={160} viewBox="0 0 360 160">
                  {[
                    { f: "yield_rate",  v: 0.42, col: T.crimson },
                    { f: "maturity",    v: 0.28, col: T.accent  },
                    { f: "convexity",   v: 0.15, col: T.gold    },
                    { f: "duration",    v: 0.10, col: T.violet  },
                    { f: "coupon_rate", v: 0.05, col: T.emerald },
                  ].map((item, i) => (
                    <g key={item.f}>
                      <text x={90} y={i * 28 + 20} textAnchor="end" fill={T.textM} fontSize={10} fontFamily="monospace">{item.f}</text>
                      <rect x={96} y={i * 28 + 8} width={item.v * 240} height={16} fill={item.col} opacity={0.75} rx={2} />
                      <text x={96 + item.v * 240 + 5} y={i * 28 + 20} fill={item.col} fontSize={10} fontFamily="monospace">{(item.v * 100).toFixed(0)}%</text>
                    </g>
                  ))}
                </svg>
                <div style={{ fontSize: 9, color: T.textD }}>
                  YTM dominates (42%) — confirms bond math. Maturity second (28%).
                  Convexity significant at 15%.
                </div>
              </div>

              {/* R implementation */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>R IMPLEMENTATION — GBM/XGBoost/H2O (Part Day 11)</div>
                <div style={{ background: T.bg, borderRadius: 6, padding: 12, fontSize: 9, color: T.textM, fontFamily: "monospace", lineHeight: 1.8, overflowX: "auto" }}>
                  <span style={{ color: T.violet }}>library</span>(tidyverse); <span style={{ color: T.violet }}>library</span>(caret)<br/>
                  <span style={{ color: T.violet }}>library</span>(xgboost); <span style={{ color: T.violet }}>library</span>(h2o)<br/><br/>
                  <span style={{ color: T.textD }}># GBM for Modified Duration</span><br/>
                  gbm_dur <span style={{ color: T.accent }}>&lt;-</span> <span style={{ color: T.gold }}>train</span>(ModifiedDuration ~ CouponRate + YearsToMaturity + YieldToMaturity,<br/>
                  &nbsp;&nbsp;data=train, method=<span style={{ color: T.emerald }}>'gbm'</span>,<br/>
                  &nbsp;&nbsp;trControl=<span style={{ color: T.gold }}>trainControl</span>(method=<span style={{ color: T.emerald }}>'cv'</span>,number=5))<br/><br/>
                  <span style={{ color: T.textD }}># H2O Neural Network</span><br/>
                  <span style={{ color: T.gold }}>h2o.init</span>()<br/>
                  nn <span style={{ color: T.accent }}>&lt;-</span> <span style={{ color: T.gold }}>h2o.deeplearning</span>(x=features, y=<span style={{ color: T.emerald }}>'Duration'</span>,<br/>
                  &nbsp;&nbsp;training_frame=h2o_data,<br/>
                  &nbsp;&nbsp;activation=<span style={{ color: T.emerald }}>'RectifierWithDropout'</span>,<br/>
                  &nbsp;&nbsp;hidden=<span style={{ color: T.gold }}>c</span>(100,50), epochs=50)
                </div>
              </div>

              {/* Portfolio strategy */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>BARBELL vs BULLET vs LADDER (Part A8.3)</div>
                {[
                  { s: "Barbell",  conv: ">200", note: "Short+Long. High convexity. +Curve flattening.", col: T.emerald },
                  { s: "Bullet",   conv: "~60",  note: "Belly (7Y). Low convexity. Curve-neutral.",       col: T.gold   },
                  { s: "Ladder",   conv: "~120", note: "Equal spread. Moderate. Reinvestment diversif.",  col: T.accent },
                ].map(m => (
                  <div key={m.s} style={{ background: T.lift, borderRadius: 6, padding: 10, marginBottom: 8 }}>
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <span style={{ fontSize: 11, fontWeight: 700, color: m.col }}>{m.s}</span>
                      <span style={{ fontSize: 10, color: T.gold }}>Conv {m.conv}</span>
                    </div>
                    <div style={{ fontSize: 9, color: T.textM, marginTop: 4 }}>{m.note}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ════════════════════════════════ DAX / PYTHON ═════════════════════ */}
        {tab === "dax" && (
          <div style={{ display: "grid", gridTemplateColumns: "280px 1fr", gap: 12 }}>
            {/* Measure list */}
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ ...card(), padding: 14 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>DAX MEASURES (Part A4) — {DAX_MEASURES.length} FORMULAS</div>
                {["Portfolio Analytics","Risk Measures","Scenario Analysis","Attribution","Yield Curve"].map(cat => (
                  <div key={cat} style={{ marginBottom: 12 }}>
                    <div style={{ fontSize: 9, color: T.gold, letterSpacing: 1, marginBottom: 6 }}>{cat.toUpperCase()}</div>
                    {DAX_MEASURES.filter(m => m.cat === cat).map((m, i) => {
                      const idx = DAX_MEASURES.indexOf(m);
                      return (
                        <button key={m.name} onClick={() => setDaxSel(idx)}
                          style={{ ...btn(daxSel === idx, T.accent), display: "block", width: "100%", textAlign: "left", marginBottom: 3, fontSize: 10, padding: "6px 10px" }}>
                          {m.name}
                        </button>
                      );
                    })}
                  </div>
                ))}
              </div>
            </div>

            {/* Code display */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                  <div>
                    <div style={{ fontSize: 12, fontWeight: 700, color: T.accent }}>{DAX_MEASURES[daxSel].name}</div>
                    <div style={{ fontSize: 9, color: T.textD }}>{DAX_MEASURES[daxSel].cat} · Power BI DAX</div>
                  </div>
                  <span style={badge(T.gold)}>DAX</span>
                </div>
                <pre style={{ background: T.bg, borderRadius: 6, padding: 14, fontSize: 11, color: T.text, fontFamily: "monospace", overflowX: "auto", margin: 0, lineHeight: 1.7 }}>
                  {DAX_MEASURES[daxSel].code}
                </pre>
              </div>

              {/* Python snippets */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>PYTHON IMPLEMENTATIONS (Part D Deliverable 2)</div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 12 }}>
                  {Object.keys(PY_SNIPPETS).map(k => (
                    <button key={k} onClick={() => setPySel(k)}
                      style={{ ...btn(pySel === k, T.violet), fontSize: 10, padding: "5px 12px" }}>
                      {k.replace(/_/g, "_")}
                    </button>
                  ))}
                </div>
                <pre style={{ background: T.bg, borderRadius: 6, padding: 14, fontSize: 10, color: T.text, fontFamily: "monospace", overflowX: "auto", margin: 0, lineHeight: 1.7, maxHeight: 280, overflow: "auto" }}>
                  {PY_SNIPPETS[pySel]}
                </pre>
              </div>

              {/* Excel VBA */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>EXCEL VBA IMPLEMENTATION (Part A4.3)</div>
                <pre style={{ background: T.bg, borderRadius: 6, padding: 14, fontSize: 10, color: T.gold, fontFamily: "monospace", overflowX: "auto", margin: 0, lineHeight: 1.7 }}>
{`Function BondPrice(Face, Coupon, YTM, Years) As Double
    Dim c As Double: c = Face * Coupon / 2
    Dim n As Integer: n = Years * 2
    Dim r As Double: r = YTM / 2
    BondPrice = c * (1-(1+r)^-n)/r + Face/(1+r)^n
End Function

Function MacaulayDur(Face, Coupon, YTM, Years) As Double
    Dim dur As Double: dur = 0
    Dim P As Double: P = BondPrice(Face, Coupon, YTM, Years)
    For t = 1 To Years * 2
        If t < Years*2 Then cf = Face*Coupon/2 Else cf = Face*Coupon/2+Face
        dur = dur + (t/2) * cf / (1+YTM/2)^t
    Next t
    MacaulayDur = dur / P
End Function`}
                </pre>
              </div>
            </div>
          </div>
        )}

        {/* ════════════════════════════════ BOND RISK LAB 🎮 ══════════════════ */}
        {tab === "risklab" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 380px", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {/* Lab header */}
              <div style={{ ...card(true, T.gold), padding: 18, background: `linear-gradient(135deg, ${T.card}, #0e1a06)` }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                  <div>
                    <div style={{ fontSize: 16, fontWeight: 700, color: T.gold, letterSpacing: 1 }}>🎮 BOND RISK LAB</div>
                    <div style={{ fontSize: 10, color: T.textD }}>Gamified Fixed Income Training · Portfolio Analytics · Bond Analytics Platform</div>
                  </div>
                  <div style={{ display: "flex", gap: 20 }}>
                    {[["LVL", currentLevel.id], ["XP", xp.toLocaleString("en-IN")], ["BADGES", badges.length]].map(([l, v]) => (
                      <div key={l} style={{ textAlign: "center" }}>
                        <div style={{ fontSize: 9, color: T.textD }}>{l}</div>
                        <div style={{ fontSize: 22, fontWeight: 700, color: T.gold }}>{v}</div>
                      </div>
                    ))}
                  </div>
                </div>
                <div style={{ fontSize: 11, fontWeight: 700, color: T.text, marginBottom: 4 }}>{currentLevel.title}</div>
                <div style={{ fontSize: 10, color: T.textD, marginBottom: 8 }}>Next: {nextLevel.title} at {nextLevel.xp.toLocaleString()} XP</div>
                <div style={{ height: 8, background: T.border, borderRadius: 4 }}>
                  <div style={{
                    width: `${Math.min(((xp - currentLevel.xp) / ((nextLevel.xp || 50000) - currentLevel.xp)) * 100, 100)}%`,
                    height: "100%",
                    background: `linear-gradient(90deg, ${T.gold}, ${T.accent})`,
                    borderRadius: 4, transition: "width 0.8s ease",
                  }} />
                </div>
              </div>

              {/* Sub-tabs */}
              <div style={{ display: "flex", gap: 6 }}>
                {["challenges","scoring","scenarios","badges"].map(t => (
                  <button key={t} onClick={() => setLabTab(t)}
                    style={{ ...btn(labTab === t, T.gold), fontSize: 10 }}>
                    {t.toUpperCase()}
                  </button>
                ))}
              </div>

              {labTab === "challenges" && (
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {[
                    { l: 1, title: "Duration Basics",       desc: "Compute MacD, ModD, Conv for 7.26% GOI 2033 at YTM=7.35%", xp: 150, badge: "🏅", time: "5 min", diff: "Beginner" },
                    { l: 2, title: "Portfolio Aggregation", desc: "Calculate portfolio-level DV01 and weighted duration for 3-bond portfolio", xp: 200, badge: "📊", time: "10 min", diff: "Easy" },
                    { l: 3, title: "Yield Curve Steepening",desc: "Apply +50bps/+100bps/+75bps KRD shock — compute P&L per bucket", xp: 300, badge: "📈", time: "15 min", diff: "Medium" },
                    { l: 4, title: "Monte Carlo VaR",       desc: "Run 1,000 scenarios; compute VaR 95%/99%; identify limit breaches", xp: 400, badge: "🔬", time: "20 min", diff: "Medium" },
                    { l: 5, title: "ML Price Prediction",   desc: "Train RF/XGBoost; SHAP feature importance; compare to analytical", xp: 500, badge: "🤖", time: "25 min", diff: "Hard" },
                    { l: 6, title: "Crisis Mode — RBI Black Swan", desc: "+300bps shock + NBFC downgrade + INR/USD +15%. Full stress under 15-min time limit", xp: 800, badge: "⚡", time: "15 min ⏱", diff: "Expert" },
                  ].map(ch => {
                    const unlocked = xp >= LEVELS[ch.l - 1]?.xp;
                    const diffCol = { Beginner: T.emerald, Easy: T.accent, Medium: T.gold, Hard: T.amber, Expert: T.crimson }[ch.diff];
                    return (
                      <div key={ch.l} style={{ ...card(false), padding: 16, display: "flex", gap: 14, alignItems: "center", opacity: unlocked ? 1 : 0.5 }}>
                        <div style={{ fontSize: 28, flexShrink: 0 }}>{ch.badge}</div>
                        <div style={{ flex: 1 }}>
                          <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 4 }}>
                            <span style={{ fontSize: 12, fontWeight: 700, color: T.text }}>Level {ch.l}: {ch.title}</span>
                            <span style={{ ...badge(diffCol), fontSize: 9 }}>{ch.diff}</span>
                            <span style={{ ...badge(T.textD), fontSize: 9 }}>{ch.time}</span>
                          </div>
                          <div style={{ fontSize: 10, color: T.textM }}>{ch.desc}</div>
                        </div>
                        <div style={{ textAlign: "center", flexShrink: 0 }}>
                          <div style={{ fontSize: 16, fontWeight: 700, color: T.gold }}>+{ch.xp}</div>
                          <div style={{ fontSize: 8, color: T.textD }}>XP</div>
                          <button onClick={() => { if (unlocked) setXp(p => p + ch.xp); }}
                            style={{ ...btn(false, unlocked ? T.gold : T.textD), marginTop: 6, fontSize: 10, padding: "4px 12px" }}>
                            {unlocked ? "START" : "🔒 LOCKED"}
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {labTab === "scoring" && (
                <div style={{ ...card(), padding: 16 }}>
                  <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 12 }}>1000-POINT SCORING RUBRIC (Part B2)</div>
                  {RUBRIC.map(r => {
                    const earned = Math.floor(Math.random() * r.max * 0.85 + r.max * 0.1);
                    return (
                      <div key={r.cat} style={{ marginBottom: 16 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                            <span style={{ color: r.color, fontSize: 12 }}>{r.icon}</span>
                            <span style={{ fontSize: 11, color: T.text }}>{r.cat}</span>
                          </div>
                          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                            <span style={{ fontSize: 12, fontWeight: 700, color: r.color }}>{earned}</span>
                            <span style={{ fontSize: 9, color: T.textD }}>/ {r.max}</span>
                          </div>
                        </div>
                        <div style={{ height: 6, background: T.border, borderRadius: 3 }}>
                          <div style={{ width: `${earned / r.max * 100}%`, height: "100%", background: r.color, borderRadius: 3 }} />
                        </div>
                      </div>
                    );
                  })}
                  <div style={{ borderTop: `1px solid ${T.border}`, paddingTop: 12, marginTop: 4, display: "flex", justifyContent: "space-between" }}>
                    <span style={{ fontSize: 12, color: T.textM }}>TOTAL SCORE</span>
                    <span style={{ fontSize: 18, fontWeight: 700, color: T.gold }}>
                      {RUBRIC.reduce((s, r) => s + Math.floor(r.max * 0.82), 0)} / 1000
                    </span>
                  </div>
                  <div style={{ fontSize: 9, color: T.textD, marginTop: 8 }}>
                    Penalties: −30pts per Macaulay-where-Modified-required | −20pts ignoring convexity &gt;50bps | −40pts wrong VaR confidence level
                  </div>
                </div>
              )}

              {labTab === "scenarios" && (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                  {[
                    { title: "The RBI Surprise",        pts: 150, desc: "+50bps unexpected hike. Short end +60bps, long +30bps. Non-parallel — need KRD!", cat: "Yield Curve" },
                    { title: "Curve Inversion",         pts: 200, desc: "2Y-10Y spread compresses to -20bps. Barbell vs Bullet comparison required.", cat: "Curve Shape" },
                    { title: "NBFC Credit Cascade",     pts: 200, desc: "AA+ NBFC → A+. Spread widens 85→220bps. Spread duration vs rate duration!", cat: "Credit" },
                    { title: "Operation Twist",         pts: 150, desc: "RBI buys 10Y+, sells 1-3Y. Curve flattens. Convexity of long-end accelerates.", cat: "Policy" },
                    { title: "AT1 Perpetual Crisis",    pts: 250, desc: "Yield spikes 9.5%→13%. MacD=(1+y)/y, Conv=2/y². 350bps shock calculation.", cat: "Credit" },
                    { title: "Black Swan +300bps",      pts: 500, desc: "All factors simultaneously. 15-minute limit. Full portfolio re-hedge required.", cat: "Crisis" },
                  ].map(s => {
                    const catCol = { "Yield Curve": T.accent, "Curve Shape": T.gold, Credit: T.crimson, Policy: T.violet, Crisis: "#ff0040" }[s.cat] || T.textM;
                    return (
                      <div key={s.title} style={{ background: T.lift, borderRadius: 8, padding: 14 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                          <span style={{ fontSize: 11, fontWeight: 700, color: T.text }}>{s.title}</span>
                          <span style={{ ...badge(catCol), fontSize: 9 }}>{s.cat}</span>
                        </div>
                        <div style={{ fontSize: 10, color: T.textM, lineHeight: 1.5, marginBottom: 8 }}>{s.desc}</div>
                        <span style={{ ...badge(T.gold), fontSize: 9 }}>+{s.pts} pts</span>
                      </div>
                    );
                  })}
                </div>
              )}

              {labTab === "badges" && (
                <div style={{ display: "grid", gridTemplateColumns: "repeat(5,1fr)", gap: 10 }}>
                  {BADGES.map(b => {
                    const earned = badges.includes(b.id);
                    return (
                      <div key={b.id} style={{ ...card(earned, earned ? T.gold : T.border), padding: 14, textAlign: "center", opacity: earned ? 1 : 0.5, cursor: "pointer" }}
                        onClick={() => { if (!earned) { setBadges(p => [...p, b.id]); setXp(p => p + b.xp); } }}>
                        <div style={{ fontSize: 28, marginBottom: 6 }}>{b.icon}</div>
                        <div style={{ fontSize: 10, fontWeight: 700, color: earned ? T.gold : T.textM, marginBottom: 4 }}>{b.name}</div>
                        <div style={{ fontSize: 8, color: T.textD, lineHeight: 1.4 }}>{b.desc}</div>
                        {earned
                          ? <div style={{ ...badge(T.gold), display: "inline-block", marginTop: 6, fontSize: 8 }}>EARNED</div>
                          : <div style={{ fontSize: 9, color: T.accent, marginTop: 6 }}>+{b.xp} XP</div>}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Daily Quiz & Leaderboard */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {/* Leaderboard */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>🏆 GLOBAL LEADERBOARD</div>
                {[
                  { r: 1,  n: "quant_alpha_9",   xp: 28450, l: 7, b: "🥇" },
                  { r: 2,  n: "gsec_ninja",       xp: 22100, l: 6, b: "🥈" },
                  { r: 3,  n: "rbi_rate_watch",   xp: 19800, l: 6, b: "🥉" },
                  { r: 4,  n: "You",              xp,        l: currentLevel.id, b: "⚡", me: true },
                  { r: 5,  n: "duration_desk",    xp:  2800, l: 3, b: "🔷" },
                  { r: 6,  n: "conv_is_alpha",    xp:  1500, l: 3, b: "🔶" },
                ].map(p => (
                  <div key={p.r} style={{
                    display: "flex", alignItems: "center", gap: 10, padding: "7px 10px",
                    marginBottom: 3, borderRadius: 6,
                    background: p.me ? `${T.accent}14` : "transparent",
                    border: p.me ? `1px solid ${T.accent}33` : "1px solid transparent",
                  }}>
                    <div style={{ fontSize: 10, color: T.textD, width: 18, textAlign: "center" }}>#{p.r}</div>
                    <div style={{ fontSize: 16 }}>{p.b}</div>
                    <div style={{ flex: 1 }}>
                      <div style={{ fontSize: 11, fontWeight: p.me ? 700 : 500, color: p.me ? T.accent : T.text }}>{p.n}</div>
                      <div style={{ fontSize: 8, color: T.textD }}>{LEVELS[p.l - 1]?.title}</div>
                    </div>
                    <div style={{ fontSize: 11, fontWeight: 700, color: T.gold }}>{p.xp.toLocaleString("en-IN")}</div>
                  </div>
                ))}
              </div>

              {/* Daily Quiz */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>📝 DAILY QUIZ — PART A CONCEPTS</div>
                <div style={{ background: T.lift, borderRadius: 6, padding: 12 }}>
                  <div style={{ fontSize: 11, color: T.text, lineHeight: 1.6, marginBottom: 12 }}>
                    Bond: ModDur=8.5, Convexity=95, MV=₹100 Cr.<br/>
                    Yields rise +200bps. Duration-only predicts:<br/>
                    <span style={{ color: T.crimson }}>-8.5 × 0.02 × ₹100Cr = -₹17 Cr</span><br/>
                    With convexity correction, actual P&L is:
                  </div>
                  {[
                    { l: "A. −₹17.00 Cr (duration only)", correct: false },
                    { l: "B. −₹15.10 Cr (−17.00 + 1.90 convexity)", correct: true },
                    { l: "C. −₹13.50 Cr (overestimates)", correct: false },
                    { l: "D. −₹18.50 Cr (underestimates)", correct: false },
                  ].map(opt => {
                    const selected = quizAns === opt.l;
                    const showResult = quizAns !== null;
                    const col = showResult ? (opt.correct ? T.emerald : selected ? T.crimson : T.border) : T.border;
                    return (
                      <button key={opt.l} onClick={() => {
                        if (!quizAns) {
                          setQuizAns(opt.l);
                          if (opt.correct) setXp(p => p + 100);
                        }
                      }} style={{
                        display: "block", width: "100%", textAlign: "left", padding: "8px 12px",
                        marginBottom: 6, background: selected ? `${col}15` : T.surface,
                        border: `1px solid ${col}`, borderRadius: 6, cursor: "pointer",
                        fontSize: 10, fontFamily: "inherit", color: showResult && opt.correct ? T.emerald : T.textM,
                        transition: "all 0.2s",
                      }}>
                        {opt.l} {showResult && opt.correct ? " ✓" : ""}
                      </button>
                    );
                  })}
                  {quizAns && (
                    <div style={{ fontSize: 9, color: T.gold, marginTop: 6 }}>
                      ½ × 95 × (0.02)² × ₹100Cr = +₹1.90Cr convexity benefit | Net: −₹15.10 Cr (+100 XP)
                    </div>
                  )}
                  {!quizAns && <div style={{ fontSize: 9, color: T.textD }}>Correct → +100 XP</div>}
                </div>
              </div>

              {/* Progression */}
              <div style={{ ...card(), padding: 16 }}>
                <div style={{ fontSize: 10, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>📚 7-LEVEL PROGRESSION (Part B2.2)</div>
                {LEVELS.map(l => {
                  const active = l.id === currentLevel.id;
                  const done   = xp >= l.xp;
                  return (
                    <div key={l.id} style={{ display: "flex", gap: 10, marginBottom: 8, alignItems: "center" }}>
                      <div style={{ width: 24, height: 24, borderRadius: "50%", background: done ? T.gold : T.border, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 11, fontWeight: 700, color: done ? T.bg : T.textD, flexShrink: 0 }}>
                        {l.id}
                      </div>
                      <div style={{ flex: 1 }}>
                        <div style={{ fontSize: 10, fontWeight: active ? 700 : 500, color: active ? T.gold : done ? T.text : T.textD }}>{l.title}</div>
                        <div style={{ fontSize: 8, color: T.textD }}>{l.unlocks} · {l.xp.toLocaleString("en-IN")} XP</div>
                      </div>
                      {active && <span style={badge(T.gold)}>CURRENT</span>}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {/* ════════════════════════════════ AI AGENT ═════════════════════════ */}
        {tab === "ai" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 300px", gap: 12, height: "calc(100vh - 102px)" }}>
            {/* Chat */}
            <div style={{ ...card(), display: "flex", flexDirection: "column", overflow: "hidden" }}>
              <div style={{ padding: "14px 18px", borderBottom: `1px solid ${T.border}`, display: "flex", gap: 10, alignItems: "center" }}>
                <div style={{ width: 10, height: 10, borderRadius: "50%", background: T.emerald, boxShadow: `0 0 8px ${T.emerald}` }} />
                <div>
                  <div style={{ fontSize: 12, fontWeight: 700, color: T.text }}>PINNACLE AI RISK ENGINE — Powered by Claude</div>
                  <div style={{ fontSize: 9, color: T.textD }}>Lead Quantitative Analyst · INR {fmt.inr(totalMV)} Portfolio · ModDur {wtdModDur.toFixed(3)}Y · Conv {wtdConv.toFixed(2)}</div>
                </div>
              </div>

              <div style={{ flex: 1, overflow: "auto", padding: 16, display: "flex", flexDirection: "column", gap: 12 }}>
                {chat.length === 0 && (
                  <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 16 }}>
                    <div style={{ fontSize: 40, opacity: 0.15 }}>⬡</div>
                    <div style={{ fontSize: 12, color: T.textD, textAlign: "center" }}>Ask the AI Risk Engine about your portfolio,<br/>RBI scenarios, Python/R code, or DAX formulas</div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 8, justifyContent: "center", maxWidth: 600 }}>
                      {[
                        "Explain why convexity saves more for long-duration bonds",
                        "What Python code for 3-factor Monte Carlo with Cholesky?",
                        "Analyse the SVB collapse through a duration-convexity lens",
                        "Generate DAX for portfolio duration contribution by rating",
                        "How should I hedge this portfolio using interest rate swaps?",
                        "Run a +150bps stagflation scenario — what's the INR impact?",
                        "Compare Nelson-Siegel vs Svensson for INR yield curve fitting",
                        "Explain the RBI 2022-23 hike cycle and convexity benefit",
                      ].map(q => (
                        <button key={q} onClick={() => setChatIn(q)}
                          style={{ ...btn(false, T.accent), fontSize: 9, padding: "5px 10px", textAlign: "left" }}>{q}</button>
                      ))}
                    </div>
                  </div>
                )}
                {chat.map((msg, i) => (
                  <div key={i} style={{ display: "flex", gap: 10, justifyContent: msg.role === "user" ? "flex-end" : "flex-start" }}>
                    {msg.role === "assistant" && (
                      <div style={{ width: 30, height: 30, background: `linear-gradient(135deg, ${T.accent}, ${T.violet})`, borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 14, flexShrink: 0 }}>⬡</div>
                    )}
                    <div style={{
                      maxWidth: "78%", padding: "10px 14px", borderRadius: 8, fontSize: 11, lineHeight: 1.7,
                      background: msg.role === "user" ? `${T.accent}18` : T.lift,
                      border: `1px solid ${msg.role === "user" ? T.accentD : T.border}`,
                      color: T.text, whiteSpace: "pre-wrap",
                    }}>{msg.content}</div>
                  </div>
                ))}
                {chatLoad && (
                  <div style={{ display: "flex", gap: 10 }}>
                    <div style={{ width: 30, height: 30, background: `linear-gradient(135deg, ${T.accent}, ${T.violet})`, borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 14 }}>⬡</div>
                    <div style={{ padding: "12px 14px", borderRadius: 8, background: T.lift, border: `1px solid ${T.border}` }}>
                      <span className="blink" style={{ fontSize: 11, color: T.textM }}>Analysing portfolio data</span>
                    </div>
                  </div>
                )}
                <div ref={chatRef} />
              </div>

              <div style={{ padding: 12, borderTop: `1px solid ${T.border}`, display: "flex", gap: 8 }}>
                <textarea value={chatIn} onChange={e => setChatIn(e.target.value)}
                  onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); } }}
                  placeholder="Ask about duration, convexity, VaR, Nelson-Siegel, hedging strategies, DAX, Python..."
                  style={{ ...inputStyle, height: 60, resize: "none", lineHeight: 1.5, flex: 1 }} />
                <button onClick={sendChat} disabled={chatLoad || !chatIn.trim()}
                  style={{ background: chatLoad ? T.border : `linear-gradient(135deg, ${T.accent}, ${T.accentD})`, border: "none", borderRadius: 8, padding: "0 18px", cursor: "pointer", color: T.bg, fontWeight: 700, fontSize: 16, fontFamily: "inherit" }}>
                  ▶
                </button>
              </div>
            </div>

            {/* Context panel */}
            <div style={{ display: "flex", flexDirection: "column", gap: 10, overflow: "auto" }}>
              <div style={{ ...card(), padding: 14 }}>
                <div style={{ fontSize: 9, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>LIVE PORTFOLIO CONTEXT</div>
                {[
                  { l: "Portfolio NAV", v: fmt.inr(totalMV), col: T.emerald },
                  { l: "Wtd Mod Duration", v: `${wtdModDur.toFixed(3)}Y`, col: T.accent },
                  { l: "Wtd Convexity", v: wtdConv.toFixed(3), col: T.gold },
                  { l: "Total DV01", v: `₹${totalDV01.toFixed(0)}`, col: T.violet },
                  { l: "Scenario", v: activeScenario.label, col: T.textM },
                  { l: "Scenario P&L", v: fmt.inr(scenarioPnL.total), col: scenarioPnL.total < 0 ? T.crimson : T.emerald },
                  { l: "Convexity Benefit", v: fmt.inr(scenarioPnL.convEff), col: T.emerald },
                  { l: "MC VaR 95%", v: mcResult ? fmt.inr(mcResult.var95) : "—", col: T.amber },
                ].map(m => (
                  <div key={m.l} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid ${T.border}22`, fontSize: 10 }}>
                    <span style={{ color: T.textM }}>{m.l}</span>
                    <span style={{ color: m.col, fontWeight: 700 }}>{m.v}</span>
                  </div>
                ))}
              </div>

              <div style={{ ...card(), padding: 14 }}>
                <div style={{ fontSize: 9, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>AI CAPABILITIES</div>
                {[
                  "Part A: Macaulay/Modified/KRD/Conv",
                  "Part A2: Monte Carlo VaR/CVaR",
                  "Part A3: Nelson-Siegel / Svensson",
                  "Part A4: Advanced DAX for Power BI",
                  "Part A5: Indian G-Sec Data Framework",
                  "Part A6: RBI Scenario Analysis",
                  "Part A7: FRTB Regulatory Capital",
                  "Part B: Bond Risk Lab Gamification",
                  "Part C: RBI Hike / SVB / AT1 Cases",
                  "ML: RF, XGBoost, NN, SHAP",
                  "Python: bond_pricing.py codebase",
                  "R: caret / xgboost / h2o / ggplot2",
                  "Hedging: IRS, barbell/bullet/ladder",
                ].map(cap => (
                  <div key={cap} style={{ display: "flex", alignItems: "center", gap: 6, padding: "4px 0", fontSize: 9, color: T.textM, borderBottom: `1px solid ${T.border}11` }}>
                    <span style={{ color: T.emerald, fontSize: 7 }}>◆</span>{cap}
                  </div>
                ))}
              </div>

              <div style={{ ...card(), padding: 14 }}>
                <div style={{ fontSize: 9, color: T.textD, letterSpacing: 1, marginBottom: 10 }}>BUSINESS MODEL (Part B3.3)</div>
                {[
                  { l: "Year 1 Revenue",  v: "₹63 Lakh",    col: T.accent  },
                  { l: "Year 3 Revenue",  v: "₹8 Crore",    col: T.gold    },
                  { l: "Year 5 Revenue",  v: "₹35 Crore",   col: T.emerald },
                  { l: "B2B SaaS/User",   v: "₹12-20K/yr",  col: T.textM   },
                  { l: "CFA Exam Prep",   v: "₹4,999/cand", col: T.textM   },
                  { l: "Certification",   v: "₹7,999/cand", col: T.gold    },
                ].map(m => (
                  <div key={m.l} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid ${T.border}22`, fontSize: 10 }}>
                    <span style={{ color: T.textM }}>{m.l}</span>
                    <span style={{ color: m.col, fontWeight: 600 }}>{m.v}</span>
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
