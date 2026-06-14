# Volatility–Volume Order Management

Implementation of **IEOR4703 Term Project 2** — *Volatility-Volume-based Order Management Utilizing Statistical and Rule-based Techniques* (Columbia, Hirsa).

> **Problem:** Given a buy/sell signal, how should we slice a parent order into limit orders so that fills are likely while slippage stays low?  
> **Approach:** Estimate empirical probability distributions of intrabar price range (range, rangeUp, rangeDown) conditioned on volatility and volume state, then place limit slices proportional to those probabilities — farther from the benchmark in high-vol regimes, nearer in low-vol regimes.

This repository contains **code only**. 1-minute OHLCV data and AIAgent signal files are not included — see [`data/README.md`](data/README.md).

---

## Project goal (from assignment brief)

The assignment asks to segment orders based on **volatility and volume** so that:

1. Limit orders have a **high fill probability**
2. **Slippage vs a benchmark** is minimized
3. Buy orders aim **below** the benchmark (buy cheaper); sell orders **above** (sell higher)

The statistical backbone is the **empirical PDF (ePDF)** of range metrics over a holding period τ, optionally conditioned on market state (volume regime, volatility regime, local trend). Performance is evaluated by **backtesting** against AIAgent reference signals.

---

## What this codebase implements

Single-file pipeline: `order_execution_project.py`

```
1-min OHLCV (multi-contract)
        │
        ▼
  Volume-based roll & stitch          ← PDF §2, Figure 1
        │
        ▼
  Select holding period τ             ← PDF §3.1 (5/15/30/45 min)
        │
        ▼
  Build τ-bars → range / rangeUp / rangeDown in ticks   ← PDF §3.2–3.4
        │
        ▼
  EWMA volume & volatility + state bins (vol, σ, trend) ← PDF §5, Algorithm 1
        │
        ▼
  Online conditional ePDF             ← PDF §4–5
        │
        ▼
  Probability-weighted limit slices   ← PDF Figure 2 (fill prob vs spread)
        │
        ▼
  Walk-forward backtest vs AIAgent    ← assignment back-test requirement
```

---

## Mapping to assignment definitions

| Assignment concept | Code | Notes |
|---|---|---|
| Holding period τ | `TAU_CANDIDATES`, `select_tau()` | Auto-pick τ with fewest missing 1-min bins |
| Tick size ε | `MARKET_TICK` | Per-exchange minimum price increment |
| Range R_{t,τ} = H − L | `feat["ell"]` | In spread units: `(H−L) / tick / ell_divisor` |
| RangeUp R^U = H − O | `feat["ell_u"]` | Used for **sell** slice placement |
| RangeDn R^D = O − L | `feat["ell_d"]` | Used for **buy** slice placement |
| EWMA / EWMV (Alg. 1) | `ewma_series()` | Uses η_{j−1} only — no look-ahead |
| State conditioning | `state = (vol_bin, sig_bin, trend_bin)` | PDF §5: volume, volatility, Δx bins |
| P(R^D = ℓε \| state) | `EPDF.prob_cond("RD", …)` | Conditional ePDF for buy depth |
| P(R^U = ℓε \| state) | `EPDF.prob_cond("RU", …)` | Conditional ePDF for sell depth |
| Backtest | `backtest_vs_aiagent_walkforward()` | Strict walk-forward, no future data |

---

## Design decisions & reasoning

### 1. Benchmark anchor = bar open (not AIAgent price)

**Why:** The assignment is about *where to hang limits relative to a known reference* at signal time. The τ-bar open is observable when the bar starts. AIAgent price is only used **after** execution to score `pnl_vs_aiagent` — never for placement. This avoids circular logic (optimizing to a price you wouldn't know when quoting).

### 2. Walk-forward ePDF (no look-ahead)

At signal time t on bar j, the ePDF counts only **completed** bars `warmup … j−1`. EWMA at step j uses η_{j−1}. State tertiles use history strictly before j. Fills are checked from bar **j+1** onward (not the same bar's high/low). See `docs/EXECUTION_RULES.md` §1 for the full guarantee table.

**Why:** Forward-looking ePDF or same-bar fills would inflate backtest performance with information unavailable at order time.

### 3. Holding period τ selected by data quality

τ ∈ {5, 15, 30, 45} minutes. The code picks the τ with the lowest percentage of bins containing fewer than 3 one-minute observations.

**Why:** Assignment allows multiple τ values; sparse bins make range statistics unreliable. Data-driven τ selection keeps ePDF estimates stable per market.

### 4. Per-exchange range calibration (`ell_divisor`)

Different markets have very different tick-scaled ranges (JPY vs Gold). Each exchange computes:

```
ell_divisor = max(1, median((H−L)/tick) / 45)
```

Compressed spread counts feed the ePDF; effective tick offsets multiply back by `ell_divisor` for limit prices.

**Why:** Without compression, JPY/GBP ePDFs are dominated by tiny ℓ values and slice logic calibrated on Gold would not transfer. This makes the **same rule engine** work across all seven markets.

### 5. Volatility regime drives distance from benchmark

`sig_bin` ∈ {0,1,2} maps to low / medium / high vol rules (`EXECUTION_RULES`):

| Regime | Behaviour | Reason |
|---|---|---|
| Low vol | Near benchmark (small offset, 78% size near touch) | Range is tight → aggressive limits still fill |
| Med vol | Moderate depth | Balance fill rate vs price improvement |
| High vol | Far from benchmark (large offset, deep book) | Wide range → need deeper limits to avoid adverse selection |

### 6. ePDF probability-weighted slicing (Rule R1)

Buy slices at spread level d get weight ∝ **P(R^D = d | state)**; sell slices ∝ **P(R^U = d | state)**. Large orders split into near (high-probability) and deep (low-probability, boosted) buckets.

**Why:** Directly implements the assignment's idea of using historical range distributions to estimate **fill probability at each spread level** (PDF Figure 2, bottom-right).

### 7. Trend & volume overlays (Rule R4)

- Buy in downtrend → hang **farther below** open (expect continuation down)
- Sell in uptrend → hang **farther above** open
- High volume → expect larger range → widen offsets

**Why:** Assignment §5 notes range depends on "previous state, locally up-trend or down-trend." Trend bin captures short-term direction; volume bin captures activity level.

### 8. Buy + high-vol special overlay (Rule R8)

When buying in high volatility, avoid parking size at d=0 (open); force a deep ladder with minimum tick distance.

**Why:** In high vol, the open is often swept through quickly; concentrating at benchmark increases adverse fill quality. Deeper limits improve average buy price when the bar range extends downward.

### 9. Volume roll for continuous history

Front-month contracts lose liquidity before expiry. Roll when back-month 60-min rolling volume ≥ 1.2× front-month for 60 consecutive minutes (PDF Figure 1).

**Why:** ePDF needs long, liquid history. Using expired illiquid contracts would bias range and volume statistics.

---

## Execution rules summary

Full rule reference: [`docs/EXECUTION_RULES.md`](docs/EXECUTION_RULES.md)

| Rule | Description |
|---|---|
| R1 | Slice size ∝ conditional ePDF mass P(R^D) or P(R^U) |
| R2 | Vol regime (sig_bin) sets offset scale, near/deep split, fill horizon |
| R3 | All limits anchored to **τ-bar open** |
| R4 | Trend + volume adjust scale, shift, near fraction |
| R6 | Large orders (qty ≥ 4): near bucket + deep bucket |
| R7 | Unfilled remainder at best achieved limit, else benchmark |
| R8 | Buy + high vol: extra-deep ladder, skip d=0 |
| R9 | Per-exchange ell_divisor + EXCHANGE_TUNING |

**Limit prices:**

```
Buy:  limit = open − eff_d × tick
Sell: limit = open + eff_d × tick
```

---

## Repository structure

```
order-execution-open/
├── order_execution_project.py   # Full pipeline (data → ePDF → execution → backtest)
├── requirements.txt
├── docs/
│   └── EXECUTION_RULES.md       # Detailed rule specification & backtest results
├── data/
│   ├── README.md                # How to place OHLC + AIAgent files
│   ├── Gold/                    # (empty — add CSVs locally)
│   ├── Nasdaq/
│   └── …                        # 7 exchange folders
└── output/                      # Generated by running the pipeline
    └── {Exchange}/
        ├── stitched_1min.csv
        ├── features_tau{N}.csv
        ├── backtest_trades.csv
        ├── execution_rules.json
        └── run_summary.json
```

---

## Setup & usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Place data under data/{Exchange}/ — see data/README.md

# Single market
python order_execution_project.py --exchange Gold

# All markets with OHLC + AIAgent files
python order_execution_project.py --all
```

### Outputs

| File | Content |
|---|---|
| `backtest_trades.csv` | Per-signal fill price, slippage, PnL vs benchmark & AIAgent |
| `run_summary.json` | Aggregate fill rate, slippage, PnL totals |
| `features_tau{N}.csv` | τ-bars with range features and state bins |
| `missing_bin_summary.csv` | τ selection diagnostics |
| `execution_rules.json` | Rules snapshot for that exchange run |
| `all_exchanges_summary.csv` | Cross-market comparison (`--all` mode) |

### Key backtest metrics

| Metric | Meaning |
|---|---|
| `slippage_ticks` | Positive = better than benchmark (bought cheaper / sold higher) |
| `pnl_vs_benchmark` | `side × (open − avg_fill) × qty` |
| `pnl_vs_aiagent` | `side × (ai_price − avg_fill) × qty` — positive beats AIAgent |
| `fill_rate` | Fraction of parent order filled within horizon |

---

## Markets implemented

Seven futures/FX markets with per-exchange tick sizes and optional tuning (`EXCHANGE_TUNING`):

- Gold, Nasdaq, EuroStoxx, HeatingOil, German Bunds, GBP, JPY

The module is **generic**: add a new folder under `data/`, register its tick in `MARKET_TICK`, and run.

---

## Reference

Course assignment: *Term Project 2 — Volatility-Volume-based Order Management* (IEOR4703, Columbia University).

Related concepts: empirical PDF of intrabar range, EWMA state binning, limit order slicing, walk-forward backtesting.

---

## License

Academic project code. Market data files provided by the course are not redistributed in this repository.
