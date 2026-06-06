<<<<<<< HEAD
# 🏦 AI-Powered Bond Portfolio Analytics

> **Live fixed income risk platform** — Duration · Convexity · Monte Carlo VaR · Nelson-Siegel Yield Curves · ML Models · Gamified Bond Risk Lab

[![React](https://img.shields.io/badge/React-18-61DAFB?style=flat&logo=react)](https://react.dev)
[![Claude AI](https://img.shields.io/badge/Claude-Sonnet_4-orange?style=flat)](https://anthropic.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)
[![Stars](https://img.shields.io/github/stars/yourusername/bond-analytics-ai?style=flat)](.)

---

## 🎯 What This Is

Two production-grade React applications that implement **institutional-quality fixed income risk analytics** in the browser — no backend required, powered by Claude AI for live Q&A.

| App | Description | Lines |
|-----|-------------|-------|
| **Pinnacle Convexity AI** | Full-stack bond portfolio dashboard with INR/multi-currency support, RBI scenarios, Nelson-Siegel curves, 10,000-scenario Monte Carlo | ~2,200 |
| **Bond Analytics Agent** | Convexity lab, yield curve builder, gamified Bond Risk Lab training platform, AI chat agent | ~1,350 |

---

## 🖥️ Live Demo

> Open either `.jsx` file in the [Claude.ai Artifacts](https://claude.ai) playground or any React sandbox.

### Pinnacle Convexity AI — 9 Tabs
| Tab | What You Get |
|-----|-------------|
| **Executive** | Live portfolio KPIs, 10 RBI stress scenarios, sector allocation donut, per-bond risk cards |
| **Portfolio** | Full analytics table (MacD, ModD, Conv, DV01, MV) with FX conversion · KRD heatmap |
| **Convexity Lab** | Interactive price-yield profile · convexity gap visualisation · adjustment table |
| **Monte Carlo** | 3-factor Cholesky engine · P&L histogram · VaR/CVaR · FRTB capital · parametric comparison |
| **Yield Curves** | Nelson-Siegel interactive builder · parallel/twist/butterfly sliders · ALCO stress matrix |
| **ML Models** | RF/XGBoost/NN performance table · SHAP bar chart · ML vs analytical sensitivity |
| **DAX / Python** | 12 production DAX measures · 5 Python code snippets · Excel VBA functions |
| **Bond Risk Lab 🎮** | 7-level gamification · XP system · challenges · leaderboard · daily quiz |
| **AI Agent** | Claude-powered chat with full portfolio context injected |

### Bond Analytics Agent — 7 Tabs
| Tab | What You Get |
|-----|-------------|
| **Dashboard** | Portfolio KPIs · scenario stress test · sector allocation · risk decomposition cards |
| **Portfolio** | Bond table with full sensitivity analysis · selected bond deep-dive |
| **Convexity Lab** | Price-yield curve vs duration approximation · convexity benefit fill |
| **Monte Carlo** | GBM simulation engine · histogram · VaR 95%/99% · ML model comparison |
| **Yield Curve** | Interactive NS builder · KRD bar chart · 2s10s spread analytics |
| **Risk Lab 🎮** | Gamified challenges · leaderboard · learning modules · daily quiz |
| **AI Agent** | Live Claude chat · DAX snippets · capability panel |

---

## 📐 Financial Mathematics Implemented

All formulas implemented from scratch in pure JavaScript/Python — no financial libraries required.

```
Bond Price:     P = C·[1−(1+r)^(−n)]/r + F·(1+r)^(−n)
Macaulay Dur:   MacD = Σ[t·PV(CF_t)] / P
Modified Dur:   ModD = MacD / (1 + y/freq)
Convexity:      Conv = Σ[t(t+1)·PV(CF_t)] / [P·freq²·(1+y/freq)²]
DV01:           DV01 = ModD · P / 10,000
Price Change:   ΔP/P ≈ −ModD·Δy + ½·Conv·(Δy)²
Nelson-Siegel:  y(τ) = β₀ + β₁·f₁(τ/λ) + β₂·f₂(τ/λ)
Parametric VaR: VaR = MV·ModD·z·σ_daily
Perp Duration:  MacD = (1+y)/y   Conv = 2/y²
```

### Portfolio (Pinnacle Convexity AI)
12 bonds across INR G-Secs, SDLs, Corporate, USD/EUR/GBP/JPY/AUD sovereigns:

| Bond | Coupon | YTM | ModD | Conv | MV |
|------|--------|-----|------|------|----|
| 7.26% GOI 2033 | 7.26% | 7.35% | 6.639 | 62.2 | ₹496 Cr |
| 6.10% GOI 2054 | 6.10% | 7.20% | 14.17 | 285 | ₹131 Cr |
| 8.90% Tata Perp | 8.90% | 9.50% | 10.53 | 222 | ₹49 Cr |
| 4.50% US T-Note | 4.50% | 4.85% | 2.840 | 11.1 | ₹167 Cr |
| 2.75% Bund 2032 | 2.75% | 2.95% | 7.640 | 77.4 | ₹137 Cr |
| ... | ... | ... | ... | ... | ... |

---

## 🤖 Monte Carlo — 3-Factor Cholesky

```javascript
// Correlation structure (calibrated to Indian G-Sec historical data)
Corr(Parallel, Twist)     = −0.30   // Rate rises flatten curve
Corr(Parallel, Butterfly) = +0.10
Corr(Twist, Butterfly)    = +0.20

// Volatilities
σ_Parallel  = 100 bps/yr   // Daily: ~6.3 bps
σ_Twist     =  50 bps/yr
σ_Butterfly =  30 bps/yr

// P&L per scenario
P&L = −ModD·Δy·MV + ½·Conv·(Δy)²·MV
```

**Output metrics:** VaR 95%, VaR 99%, CVaR 95%, CVaR 99%, 10-day VaR, FRTB IMA capital

---

## 📈 Nelson-Siegel Yield Curve

Interactive parameter sliders with live curve update:

```
y(τ) = β₀ + β₁·[(1−e^(−τ/λ))/(τ/λ)] + β₂·[(1−e^(−τ/λ))/(τ/λ) − e^(−τ/λ)]

β₀ = Long-run level    β₁ = Slope    β₂ = Curvature    λ = Decay
```

Supports parallel shift, twist, and butterfly shocks independently.

---

## 🎮 Bond Risk Lab — Gamification

Inspired by real fixed income training gaps at Treasury desks and ALM teams.

**7 Levels:** Analyst Trainee → Junior Analyst → Risk Analyst → Senior Risk Analyst → Portfolio Risk Manager → Head of FI Risk → Chief Risk Officer

**1,000-Point Scoring Rubric:**
- Duration & Convexity Accuracy: 250 pts
- Portfolio Risk Computation: 200 pts
- Monte Carlo & VaR: 200 pts
- Machine Learning Quality: 150 pts
- Yield Curve Modelling: 100 pts
- Speed & Reporting: 100 pts

**10 Achievement Badges:** Duration Master · Convexity Guru · MC Architect · ML Engineer · VaR Champion · Nelson-Siegel Wizard · Key Rate Ninja · Crisis Survivor · Speed Demon · Hedging Hero

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| UI Framework | React 18 (hooks only, no router) |
| Styling | Inline CSS-in-JS (zero dependencies) |
| Charts | Pure SVG — custom-built histograms, yield curves, convexity profiles |
| AI | Anthropic Claude API (`claude-sonnet-4-20250514`) |
| Math | Vanilla JS — all bond formulas implemented from scratch |
| State | `useState`, `useMemo`, `useCallback`, `useRef` |

**Zero external dependencies** beyond React itself and the Anthropic API call.

---

## 🚀 Getting Started

### Option 1: Claude.ai Artifacts (easiest)
1. Open [claude.ai](https://claude.ai)
2. Start a new conversation
3. Paste the contents of `pinnacle-convexity-ai.jsx` and ask Claude to render it

### Option 2: CodeSandbox / StackBlitz
1. Create a new React sandbox
2. Replace `App.jsx` with the file contents
3. The app renders immediately — no install needed

### Option 3: Local Vite
```bash
npm create vite@latest bond-analytics -- --template react
cd bond-analytics
# Replace src/App.jsx with the file contents
npm install && npm run dev
```

### AI Agent (optional)
The AI Agent tab calls the Anthropic API. To enable it, the app must be served through Claude.ai Artifacts (API key is injected automatically) or you can modify the fetch call to include your own key.

---

## 📁 Repository Structure

```
bond-analytics-ai/
├── pinnacle-convexity-ai.jsx    # Full Pinnacle FIP dashboard (9 tabs, 2,200 lines)
├── bond-analytics-agent.jsx     # Bond Risk Lab platform  (7 tabs, 1,350 lines)
├── README.md                    # This file
└── LICENSE                      # MIT
```

---

## 📸 Screenshots

### Executive Dashboard
- Live portfolio NAV with 10 RBI/ALCO stress scenarios
- Duration/Convexity/DV01/VaR KPI cards
- Sector allocation donut with FX breakdown

### Convexity Lab
- Price-yield curve (actual vs duration-only approximation)
- Convexity benefit shaded area
- ±200bps sensitivity table

### Monte Carlo
- P&L distribution histogram (green = profit, amber = VaR 95%, red = VaR 99%)
- FRTB IMA capital estimates
- 3 VaR method comparison

### Bond Risk Lab
- XP bar, level progression
- Challenge cards with difficulty tags
- Global leaderboard

---

## 📚 Key Concepts Demonstrated

- **Why convexity matters:** For a +250bps shock (RBI 2022-23 hike cycle), convexity saved ~3.75% of portfolio value on a gilt fund (½ × 120 × 0.025²)
- **SVB lesson:** MBS negative convexity amplified duration losses by $2.5B beyond initial estimates
- **Non-parallel shifts:** Yield curve doesn't always move uniformly — KRD decomposition shows exposure by tenor bucket
- **ML vs analytical:** XGBoost (R²=0.962) captures non-linearities beyond 2nd-order convexity approximation at |Δy| > 100bps

---

## 🤝 Contributing

Pull requests welcome. Areas for improvement:
- [ ] Add real yield curve data from FRED/CCIL API
- [ ] Implement callable bond effective duration (finite difference)
- [ ] Add OAS / Z-spread analytics
- [ ] Export portfolio report to PDF
- [ ] Add more bond types (FRN, inflation-linked)

---

## 📄 License

MIT — free to use, modify, and distribute. Attribution appreciated.

---

*Built with React + Claude AI · Fixed income analytics for everyone*
=======
# Bond-Analytics-AI
>>>>>>> 7345f4cc4234ee9c47bb53a96faebc54c187b9ad
