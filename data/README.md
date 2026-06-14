# Data Setup

This repository does **not** include the 1-minute OHLCV futures data or AIAgent signal files (course-provided). Place them locally under `data/{Exchange}/`.

## Directory layout (one folder per market)

```
data/
├── Gold/
│   ├── {contract1}.csv          # 1-min OHLCV
│   ├── {contract2}.csv
│   └── AIAgent*.csv             # buy/sell signals for backtest
├── Nasdaq/
├── EuroStoxx/
├── HeatingOil/
├── German Bunds - German Government Bonds/
├── GBP - British Pound/
└── JPY - Japanese Yen/
```

## OHLC file format

No header. Six columns per row:

```
datetime, open, high, low, close, volume
2021.02.05.09:30:00, 3885.25, 3886.25, 3884.00, 3885.00, 9295
```

Datetime format: `%Y.%m.%d.%H:%M:%S`

## AIAgent file format

No header. Five columns:

```
day, hour, minute, price, signal
```

- `signal > 0` → buy; `signal < 0` → sell; `signal = 0` → no action
- `|signal|` → order size (quantity)

## Supported markets & tick sizes

| Folder name | Instrument | Tick (ε) |
|---|---|---|
| `Nasdaq` | Nasdaq Futures (NQ) | 0.25 |
| `Gold` | Gold Futures (GC) | 0.1 |
| `EuroStoxx` | Euro Stoxx | 1.0 |
| `German Bunds - German Government Bonds` | German 10-yr Bund (RX) | 0.01 |
| `HeatingOil` | Heating Oil | 0.0001 |
| `GBP - British Pound` | GBPUSD | 0.0001 |
| `JPY - Japanese Yen` | JPYUSD | 0.000001 |

The course brief also lists ES, TY, HG, SI, Soybeans, CL, EURUSD — the pipeline is **generic**; add any market by creating a subfolder, setting tick size in `MARKET_TICK` inside `order_execution_project.py`, and supplying OHLC + AIAgent files.

## Data cleaning rules (applied automatically)

1. Drop days where the number of 1-min bars is below **90%** of the maximum daily count for that contract.
2. Stitch consecutive contract files by **volume roll**: when the next contract's 60-min rolling mean volume ≥ 1.2× the front contract for 60 consecutive minutes, roll to the back contract (see project PDF Figure 1).

After placing data, run:

```bash
python order_execution_project.py --exchange Gold
# or all markets:
python order_execution_project.py --all
```
