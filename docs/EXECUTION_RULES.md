# Order Execution Rules (IEOR4703 Term Project 2)

Volatility–volume order management with **ePDF probability slicing**, anchored at **benchmark (bar open)** only.  
**AIAgent price is never used for placement** — only for post-hoc PnL comparison in backtest.

Implementation: `order_execution_project.py`

---

## 1. No look-ahead guarantees

| Component | Rule |
|-----------|------|
| EWMA / EWMV | Uses \(\eta_{j-1}\) only (paper Algorithm 1) |
| State bins | Tertiles from history **strictly before** bar \(j\); trend = `close[j-1] - close[j-2]` |
| ePDF at signal | Counts from **completed** bars `warmup … j-1` only |
| Benchmark | `open[j]` of the τ-bar that **contains** the signal time |
| Signal → bar map | `bar_start ≤ t_signal < bar_start + τ` (never a later bar) |
| Limit fills | High/low checked from bar **j+1** onward (not same bar as signal) |
| OHLC filter | Skip signal if no 1-min bar within **5 minutes backward** |
| AIAgent | **Not** used for order placement |

---

## 2. Data pipeline (per exchange)

1. **Load & clean** each contract CSV (1-min OHLCV); drop days with &lt; 90% of max daily bar count.
2. **Volume roll**: stitch contracts when next contract’s 60-min rolling volume ≥ 1.2× previous for 60 consecutive minutes (else roll at next contract start).
3. **Select τ** ∈ {5, 15, 30, 45} min: minimize % of bins with &lt; 3 one-minute observations.
4. **Build τ-bars**: open = first open, high/low = max/min, close = last close, volume = sum.
5. **Features**: range / rangeUp / rangeDown in ticks; EWMA state; `(vol_bin, sig_bin, trend_bin)`.

---

## 3. Per-exchange calibration (volume & range)

Each exchange computes from its own τ-bar history:

```text
ell_divisor = max(1, median((H−L)/tick) / 45)
```

- **ePDF** uses compressed spreads `ell / ell_divisor` (caps at 80) so JPY/GBP behave like Gold-scale.
- **Limit distance** in price ticks: `eff_d = (round(d × scale) + shift) × ell_divisor`.
- **Volume / vol overlays** on `resolve_execution_rules`:
  - `vol_bin` 0/1/2 → offset × 0.90 / 1.00 / 1.15  
  - `sig_bin` 0/1/2 → offset × 0.88 / 1.00 / 1.18  

### Exchange-specific tuning (`EXCHANGE_TUNING`)

| Exchange | Extra buy/sell placement |
|----------|--------------------------|
| **JPY** | Deeper buys (med/high vol); `buy_min_depth` ≈ 0.022% of price; JPY med-vol buy overlay |
| **GBP** | Moderate med-vol buy depth |
| **HeatingOil** | High-vol buy/sell scale |
| **Bunds** | Med-vol buy; low-vol nearer |

---

## 4. Market state

`state = (vol_bin, sig_bin, trend_bin)` each in `{0, 1, 2}`:

| Index | Field | Meaning |
|-------|--------|---------|
| 0 | `vol_bin` | Volume EWMA tertile (low / med / high) |
| 1 | `sig_bin` | Range volatility EWMA tertile → **vol regime** |
| 2 | `trend_bin` | 0 = down, 1 = flat, 2 = up (`close[j-1] - close[j-2]` vs tick) |

---

## 5. Limit prices (benchmark only)

Let `open` = benchmark = open of τ-bar \(j\) containing the signal.

| Side | Limit at effective offset `eff_d` |
|------|-----------------------------------|
| **Buy** (+1) | `open - eff_d × tick` |
| **Sell** (-1) | `open + eff_d × tick` |

```text
eff_d = max(0, round(d × offset_scale) + offset_shift)
```

For buys/sells with `d > 0`, enforce minimum distance: `min_eff_ticks_buy` / `min_eff_ticks_sell`.

---

## 6. Vol regime base parameters (`sig_bin`)

| Regime | Name | offset_scale | offset_shift | min_buy / min_sell ticks | large_near_frac | deep_boost | max @ open |
|--------|------|--------------|--------------|--------------------------|-----------------|------------|------------|
| 0 | low_vol | 0.45 | 0 | 0 / 0 | 78% | 0.05 | 15% |
| 1 | med_vol | 1.30 | 2 | 8 / 6 | 40% | 0.22 | 5% |
| 2 | high_vol | 2.45 | 8 | 18 / 14 | 28% | 0.40 | 2% |

Also: `max_levels_small` / `large`, `small_deep_boost`, `fill_horizon_extra` per regime (see code `EXECUTION_RULES`).

---

## 7. Trend & volume overlays (R4)

Applied on top of vol regime:

| Condition | Effect |
|-----------|--------|
| **Buy + downtrend** | `scale × 1.55`, `shift + 5`, `near_frac × 0.82` |
| **Buy + uptrend** | `scale × 0.85`, `shift - 1` (min 0) |
| **Sell + uptrend** | `scale × 1.55`, `shift + 5`, `near_frac × 0.82` |
| **Sell + downtrend** | `scale × 0.85`, `shift - 1` |
| **High volume** (`vol_bin=2`) | `scale × 1.10`, `shift + 2` |
| **Low volume** (`vol_bin=0`) | `scale × 0.92` |

`large_near_frac` clipped to [0.15, 0.85].

---

## 8. Buy + high volatility overlay (R8)

When **buy** and **`sig_bin = 2`**:

| Parameter | Value |
|-----------|--------|
| offset_scale_mult | × 1.38 |
| offset_shift_add | + 10 |
| min_eff_ticks_buy floor | 30 |
| near_frac_mult | × 0.62 |
| deep_boost_mult | × 1.50 |
| small_deep_boost_add | + 0.18 |
| Extra levels (small / large) | +14 / +22 |
| fill_horizon_extra | +4 |
| depth_weight (small orders) | 0.42 |
| force_min_deep_levels | 10 |
| Skip d=0 | Prefer not to park size at open |

**Buy + med vol** (`sig_bin=1`): `scale × 1.12`, `shift + 4`, `min_buy ≥ 12`, `near_frac × 0.88`.

---

## 9. Slice sizing (ePDF)

- Use conditional mass: **buy** → `P(R^D = d | state)`; **sell** → `P(R^U = d | state)`.
- **Small order**: weight ∝ `P(d) × (1 + small_deep_boost×d + depth_weight×d)`.
- **Large order** (`qty ≥ 4`): split into **near** (high-P levels) and **deep** (farther levels); deep weights ∝ `P(d) × (1 + deep_boost×d)`; high-vol buys force ≥ 10 deep levels.
- Cap quantity at **d = 0** to `max_frac_at_benchmark` of total; renormalize excess to deeper levels.

---

## 10. Fill simulation

1. Place limits at prices from §4 using slices from §8.
2. Check fills on bars **j+1, j+2, …** only (horizon = base + `fill_horizon_extra`).
3. **Remainder** (unfilled qty): fill at **best limit price achieved** if any; else at **benchmark open**.

Base horizons: small = 5 bars, large = 12 bars (τ-bars).

---

## 11. Backtest vs AIAgent

| Metric | Formula |
|--------|---------|
| vs benchmark | `side × (open − avg_fill) × qty` |
| vs AIAgent | `side × (ai_price − avg_fill) × qty` |
| Beat AI | positive ⇒ better than AI filling 100% at `ai_price` |

**AI price is only used here**, not in §4–§9.

---

## 12. Market ticks

| Exchange | tick |
|----------|------|
| EuroStoxx | 1.0 |
| Nasdaq | 0.25 |
| Gold | 0.1 |
| German Bunds | 0.01 |
| GBP | 0.0001 |
| HeatingOil | 0.0001 |
| JPY | 0.000001 |

---

## 13. All exchanges — latest backtest (no look-ahead + calibration)

τ = 45 min for all runs below. Run: `python order_execution_project.py --all`

| Exchange | Trades | PnL vs Benchmark | **PnL vs AI** | Beat AI % | Buy vs AI | Sell vs AI |
|----------|--------|------------------|---------------|-----------|-----------|------------|
| Nasdaq | 18,932 | +1,799,976 | **+1,895,484** | 77.6% | +1,834,174 | +61,310 |
| EuroStoxx | 17,870 | +1,154,274 | **+1,287,885** | 82.9% | +1,272,183 | +15,702 |
| Gold | 19,711 | +281,240 | **+203,712** | 78.5% | +140,264 | +63,448 |
| HeatingOil | 6,314 | +426 | **+50,485** | 58.4% | +50,471 | +14 |
| German Bunds | 12,992 | +2,889 | **+3,687** | 78.5% | +4,229 | −542 |
| GBP | 13,745 | +1,790 | **+1,727** | 64.4% | +684 | +1,043 |
| JPY | 12,662 | +62 | **+17** | 56.5% | +16 | +1 |

**Totals:** vs benchmark **+3,240,656** · vs AI **+3,442,997** · **7 / 7** exchanges beat AI.

Outputs:

- `output/all_exchanges_summary.csv`
- `output/all_exchanges_benchmark_vs_ai.csv`
- `output/{Exchange}/backtest_trades.csv`
- `output/{Exchange}/execution_rules.json`

---

## 14. Rule ID quick reference

| ID | Summary |
|----|---------|
| R1 | Slice size ∝ ePDF `P(R^D)` / `P(R^U)` |
| R2 | Vol regime sets distance & near/deep split |
| R3 | Anchor = benchmark open only |
| R4 | Trend + volume adjust scale/shift/near_frac |
| R5 | (reserved) |
| R6 | Large orders: near + deep buckets |
| R7 | Remainder at best fill or open |
| R8 | Buy + high vol: extra-deep ladder |
| R9 | Per-exchange `ell_divisor` + `EXCHANGE_TUNING` |
