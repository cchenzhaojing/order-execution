#!/usr/bin/env python3
"""
IEOR4703 Term Project 2 – Volatility-Volume Order Management
Single-exchange pipeline: merge by volume roll, missing-bin analysis, ePDF,
state conditioning, backtest vs AIAgent signals.

Usage:
    python order_execution_project.py --exchange Gold
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & market config
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "output"

MARKET_TICK = {
    "Gold": 0.1,
    "Nasdaq": 0.25,
    "EuroStoxx": 1.0,
    "HeatingOil": 0.0001,
    "GBP - British Pound": 0.0001,
    "JPY - Japanese Yen": 0.000001,
    "German Bunds - German Government Bonds": 0.01,
}

TAU_CANDIDATES = [5, 15, 30, 45]
MIN_OBS_PER_BIN = 3
DAILY_COVERAGE = 0.90

# Volume roll (from clean_df.ipynb)
ROLL_W = 60
ROLL_R = 1.2
ROLL_K = 60

# ePDF / states
EWMA_HALF_LIFE = 20
M_BINS = N_BINS = K_BINS = 3
EPDF_WARMUP = 200
MAX_SPREAD = 80
LARGE_ORDER_THRESHOLD = 4
MIN_LEVEL_PROB = 0.003
FILL_HORIZON_SMALL = 5
FILL_HORIZON_LARGE = 12
TARGET_MEDIAN_ELL = 45  # reference for per-exchange ell compression (Gold-like)

# Per-exchange buy/sell tuning (med/high vol placement)
EXCHANGE_TUNING: Dict[str, Dict] = {
    "JPY - Japanese Yen": {
        "buy_med_vol_scale": 1.85,
        "sell_med_vol_scale": 1.40,
        "buy_high_vol_scale": 1.30,
        "sell_high_vol_scale": 1.20,
        "buy_min_depth_pct_of_price": 0.00022,
        "med_vol_near_frac_mult": 0.72,
        "low_vol_near_frac_mult": 1.08,
    },
    "GBP - British Pound": {
        "buy_med_vol_scale": 1.25,
        "sell_med_vol_scale": 1.15,
        "buy_min_depth_pct_of_price": 0.00008,
    },
    "HeatingOil": {
        "buy_high_vol_scale": 1.20,
        "sell_high_vol_scale": 1.15,
    },
    "German Bunds - German Government Bonds": {
        "buy_med_vol_scale": 1.15,
        "low_vol_near_frac_mult": 1.05,
    },
}

# ---------------------------------------------------------------------------
# APPLIED EXECUTION RULES (vol regime × ePDF probability slicing)
# sig_bin from state (vol_bin, sig_bin, trend_bin): 0=low vol, 1=med, 2=high vol
# ---------------------------------------------------------------------------
EXECUTION_RULES: Dict[int, Dict] = {
    0: {  # LOW volatility → hang NEAR benchmark
        "name": "low_vol",
        "offset_scale": 0.45,
        "offset_shift": 0,
        "min_eff_ticks_buy": 0,
        "min_eff_ticks_sell": 0,
        "max_levels_small": 10,
        "max_levels_large": 20,
        "large_near_frac": 0.78,
        "deep_boost": 0.05,
        "small_deep_boost": 0.04,
        "max_frac_at_benchmark": 0.15,
        "fill_horizon_extra": 0,
    },
    1: {  # MEDIUM volatility
        "name": "med_vol",
        "offset_scale": 1.30,
        "offset_shift": 2,
        "min_eff_ticks_buy": 8,
        "min_eff_ticks_sell": 6,
        "max_levels_small": 14,
        "max_levels_large": 28,
        "large_near_frac": 0.40,
        "deep_boost": 0.22,
        "small_deep_boost": 0.12,
        "max_frac_at_benchmark": 0.05,
        "fill_horizon_extra": 2,
    },
    2: {  # HIGH volatility → hang FAR
        "name": "high_vol",
        "offset_scale": 2.45,
        "offset_shift": 8,
        "min_eff_ticks_buy": 18,
        "min_eff_ticks_sell": 14,
        "max_levels_small": 22,
        "max_levels_large": 45,
        "large_near_frac": 0.28,
        "deep_boost": 0.40,
        "small_deep_boost": 0.20,
        "max_frac_at_benchmark": 0.02,
        "fill_horizon_extra": 4,
    },
}

# Buy + high-vol overlay (sig_bin=2): deeper book only for long side
BUY_HIGH_VOL_OVERLAY = {
    "offset_scale_mult": 1.38,
    "offset_shift_add": 10,
    "min_eff_ticks_floor": 30,
    "near_frac_mult": 0.62,
    "deep_boost_mult": 1.50,
    "small_deep_boost_add": 0.18,
    "max_levels_small_add": 14,
    "max_levels_large_add": 22,
    "fill_horizon_extra_add": 4,
    "depth_weight": 0.42,
    "force_min_deep_levels": 10,
}


# ---------------------------------------------------------------------------
# Data loading & contract stitching (clean_df.ipynb logic)
# ---------------------------------------------------------------------------
def load_and_clean_one_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None)
    df.columns = ["datetime", "open", "high", "low", "close", "volume"]
    df["datetime"] = pd.to_datetime(
        df["datetime"], format="%Y.%m.%d.%H:%M:%S", errors="coerce"
    )
    df = df.dropna(subset=["datetime"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df.sort_values("datetime").set_index("datetime")
    df = df[~df.index.duplicated(keep="last")]
    df["date"] = df.index.normalize()
    daily_counts = df.groupby("date").size()
    if daily_counts.empty:
        return df.drop(columns=["date"], errors="ignore")
    threshold = daily_counts.max() * DAILY_COVERAGE
    valid_dates = daily_counts[daily_counts >= threshold].index
    df = df[df["date"].isin(valid_dates)]
    return df.drop(columns=["date"])


def find_roll_time_by_volume(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    vol_col: str = "volume",
    w: int = ROLL_W,
    r: float = ROLL_R,
    k: int = ROLL_K,
) -> Optional[pd.Timestamp]:
    idx = df_a.index.intersection(df_b.index)
    if len(idx) == 0:
        return None
    v_a = df_a.loc[idx, vol_col].rolling(w, min_periods=w).mean()
    v_b = df_b.loc[idx, vol_col].rolling(w, min_periods=w).mean()
    lead = (v_b >= r * v_a).astype(int)
    confirm = lead.rolling(k, min_periods=k).sum() == k
    if not confirm.any():
        return None
    return confirm[confirm].index[0]


def sort_dfs_by_start(dfs: List[Tuple[str, pd.DataFrame]]) -> List[Tuple[pd.Timestamp, pd.Timestamp, str, pd.DataFrame]]:
    meta = []
    for name, df in dfs:
        if df is None or df.empty:
            continue
        meta.append((df.index.min(), df.index.max(), name, df))
    meta.sort(key=lambda x: x[0])
    return meta


def compute_roll_schedule(
    sorted_meta: List[Tuple[pd.Timestamp, pd.Timestamp, str, pd.DataFrame]],
    vol_col: str = "volume",
    w: int = ROLL_W,
    r: float = ROLL_R,
    k: int = ROLL_K,
) -> List[Tuple[str, str, pd.Timestamp]]:
    roll_times = []
    for i in range(len(sorted_meta) - 1):
        _, _, name_a, df_a = sorted_meta[i]
        _, _, name_b, df_b = sorted_meta[i + 1]
        t = find_roll_time_by_volume(df_a, df_b, vol_col=vol_col, w=w, r=r, k=k)
        if t is None:
            t = df_b.index.min()
        roll_times.append((name_a, name_b, t))
    return roll_times


def stitch_by_roll_schedule(
    sorted_meta: List[Tuple[pd.Timestamp, pd.Timestamp, str, pd.DataFrame]],
    roll_times: List[Tuple[str, str, pd.Timestamp]],
) -> pd.DataFrame:
    cut_times = [t for _, _, t in roll_times]
    pieces = []
    for i, (_, _, name, df) in enumerate(sorted_meta):
        d = df.sort_index().copy()
        if i == 0:
            seg = d.loc[d.index < cut_times[0]]
        elif i == len(sorted_meta) - 1:
            seg = d.loc[d.index >= cut_times[-1]]
        else:
            seg = d.loc[(d.index >= cut_times[i - 1]) & (d.index < cut_times[i])]
        seg = seg.copy()
        seg["_contract"] = name
        pieces.append(seg)
    return pd.concat(pieces, axis=0).sort_index()


def merge_exchange_by_volume(exchange_dir: Path) -> Tuple[pd.DataFrame, List[Tuple[str, str, pd.Timestamp]]]:
    files = sorted(
        f
        for f in exchange_dir.glob("*.csv")
        if not f.name.lower().startswith("aiagent")
    )
    dfs: List[Tuple[str, pd.DataFrame]] = []
    for fp in files:
        name = fp.stem
        df = load_and_clean_one_csv(fp)
        if df.empty:
            continue
        dfs.append((name, df))
    if not dfs:
        raise ValueError(f"No OHLC files in {exchange_dir}")
    sorted_meta = sort_dfs_by_start(dfs)
    if len(sorted_meta) == 1:
        only = sorted_meta[0][3].copy()
        only["_contract"] = sorted_meta[0][2]
        return only, []
    roll_times = compute_roll_schedule(sorted_meta)
    stitched = stitch_by_roll_schedule(sorted_meta, roll_times)
    return stitched, roll_times


# ---------------------------------------------------------------------------
# Missing-bin analysis (pick tau)
# ---------------------------------------------------------------------------
def analyze_missing_bins(
    df_1min: pd.DataFrame, tau_candidates: List[int] = TAU_CANDIDATES, min_obs: int = MIN_OBS_PER_BIN
) -> pd.DataFrame:
    """Partition [t_min, t_max] into tau-minute bins; count 1-min rows per bin."""
    t0, t1 = df_1min.index.min(), df_1min.index.max()
    rows = []
    for tau in tau_candidates:
        edges = pd.date_range(t0, t1, freq=f"{tau}min")
        if len(edges) < 2:
            continue
        counts = []
        for i in range(len(edges) - 1):
            left, right = edges[i], edges[i + 1]
            n = ((df_1min.index >= left) & (df_1min.index < right)).sum()
            counts.append(n)
        counts = np.array(counts, dtype=int)
        n_bins = len(counts)
        n_missing = int((counts < min_obs).sum())
        rows.append(
            {
                "tau_min": tau,
                "n_bins": n_bins,
                "n_missing_bins": n_missing,
                "pct_missing_bins": 100.0 * n_missing / n_bins if n_bins else 0.0,
                "mean_obs_per_bin": float(counts.mean()) if n_bins else 0.0,
                "median_obs_per_bin": float(np.median(counts)) if n_bins else 0.0,
                "min_obs_per_bin": int(counts.min()) if n_bins else 0,
            }
        )
    return pd.DataFrame(rows)


def select_tau(missing_summary: pd.DataFrame) -> int:
    """Pick tau with lowest missing-bin %; tie-break by larger tau."""
    s = missing_summary.sort_values(["pct_missing_bins", "tau_min"], ascending=[True, False])
    return int(s.iloc[0]["tau_min"])


# ---------------------------------------------------------------------------
# tau-minute bars & range features (paper)
# ---------------------------------------------------------------------------
def make_tau_bars(df_1min: pd.DataFrame, tau: int) -> pd.DataFrame:
    o = df_1min["open"].resample(f"{tau}min", label="left", closed="left").first()
    h = df_1min["high"].resample(f"{tau}min", label="left", closed="left").max()
    l = df_1min["low"].resample(f"{tau}min", label="left", closed="left").min()
    c = df_1min["close"].resample(f"{tau}min", label="left", closed="left").last()
    v = df_1min["volume"].resample(f"{tau}min", label="left", closed="left").sum()
    bars = pd.concat([o, h, l, c, v], axis=1)
    bars.columns = ["open", "high", "low", "close", "volume"]
    return bars.dropna(subset=["open", "high", "low", "close"])


def spreads_from_ohlc(bars: pd.DataFrame, tick: float, ell_divisor: float = 1.0) -> pd.DataFrame:
    """Spread counts in ticks; divide by ell_divisor to normalize range across exchanges."""
    out = bars.copy()
    div = max(1.0, float(ell_divisor))
    out["ell_u"] = np.clip(np.round((out["high"] - out["open"]) / tick / div), 0, MAX_SPREAD).astype(int)
    out["ell_d"] = np.clip(np.round((out["open"] - out["low"]) / tick / div), 0, MAX_SPREAD).astype(int)
    out["ell"] = np.clip(out["ell_u"] + out["ell_d"], 0, MAX_SPREAD)
    return out


def compute_exchange_calibration(bars: pd.DataFrame, tick: float) -> Dict:
    """
    Calibrate ell_divisor so median range maps to TARGET_MEDIAN_ELL (ePDF usable).
    Also store volume/price stats for per-exchange offset tuning.
    """
    tmp = spreads_from_ohlc(bars, tick, ell_divisor=1.0)
    med_ell = float(np.median(tmp["ell"].values))
    med_vol = float(np.median(tmp["volume"].values))
    med_open = float(np.median(tmp["open"].values))
    ell_divisor = max(1.0, med_ell / TARGET_MEDIAN_ELL)
    return {
        "ell_divisor": ell_divisor,
        "median_ell_raw": med_ell,
        "median_volume": med_vol,
        "median_open": med_open,
        "target_median_ell": TARGET_MEDIAN_ELL,
    }


def ewma_series(x: np.ndarray, half_life: int) -> np.ndarray:
    """Algorithm 1 from paper – uses x[j-1] at step j (no look-ahead)."""
    n = len(x)
    lam = 2.0 ** (-1.0 / half_life)
    ewma = np.zeros(n)
    ewmv = np.zeros(n)
    sum_w = 0.0
    sum_wx = 0.0
    sum_wss = 0.0
    for j in range(n):
        if j == 0:
            ewma[j] = 0.0
            ewmv[j] = 0.0
            continue
        eta = x[j - 1]
        if j == 1:
            sum_w = 1.0
            sum_wx = eta
            ewma[j] = sum_wx / sum_w
            sum_wss = (eta - ewma[j]) ** 2
            ewmv[j] = np.sqrt(sum_wss / sum_w) if sum_w > 0 else 0.0
        else:
            sum_w = lam * sum_w + 1.0
            sum_wx = lam * sum_wx + eta
            ewma[j] = sum_wx / sum_w
            sum_wss = lam * sum_wss + (eta - ewma[j]) ** 2
            ewmv[j] = np.sqrt(sum_wss / sum_w) if sum_w > 0 else 0.0
    return ewma, ewmv


def assign_tertile_bins(series: np.ndarray, j: int) -> int:
    """Bin using history strictly before j."""
    hist = series[:j]
    hist = hist[np.isfinite(hist)]
    if len(hist) < 30:
        return 1
    q1, q2 = np.quantile(hist, [1 / 3, 2 / 3])
    val = series[j - 1]
    if val <= q1:
        return 0
    if val <= q2:
        return 1
    return 2


def build_features(
    bars: pd.DataFrame, tick: float, ell_divisor: float = 1.0, half_life: int = EWMA_HALF_LIFE
) -> pd.DataFrame:
    feat = spreads_from_ohlc(bars, tick, ell_divisor=ell_divisor)
    ell = feat["ell"].to_numpy(dtype=float)
    vol = feat["volume"].to_numpy(dtype=float)
    ewma_ell, ewmv_ell = ewma_series(ell, half_life)
    ewma_vol, _ = ewma_series(vol, half_life)
    close = feat["close"].to_numpy()
    delta_x = np.zeros(len(feat))
    delta_x[1:] = close[1:] - close[:-1]

    vol_bin = np.zeros(len(feat), dtype=int)
    sig_bin = np.zeros(len(feat), dtype=int)
    trend_bin = np.ones(len(feat), dtype=int)
    for j in range(1, len(feat)):
        vol_bin[j] = assign_tertile_bins(ewma_vol, j)
        sig_bin[j] = assign_tertile_bins(ewmv_ell, j)
        dx = delta_x[j - 1]
        if dx > tick:
            trend_bin[j] = 2
        elif dx < -tick:
            trend_bin[j] = 0
        else:
            trend_bin[j] = 1

    feat["ewma_range"] = ewma_ell
    feat["ewmv_range"] = ewmv_ell
    feat["ewma_vol"] = ewma_vol
    feat["vol_bin"] = vol_bin
    feat["sig_bin"] = sig_bin
    feat["trend_bin"] = trend_bin
    feat["state"] = list(zip(vol_bin, sig_bin, trend_bin))
    return feat


# ---------------------------------------------------------------------------
# ePDF (unconditional + conditional)
# ---------------------------------------------------------------------------
@dataclass
class EPDF:
    max_spread: int = MAX_SPREAD
    counts_uncond: Dict[str, Dict[int, int]] = field(default_factory=dict)
    counts_cond: Dict[str, Dict[Tuple, Dict[int, int]]] = field(default_factory=dict)

    def _ensure(self):
        for kind in ("R", "RU", "RD"):
            self.counts_uncond.setdefault(kind, {})
            self.counts_cond.setdefault(kind, {})

    def update(self, ell: int, ell_u: int, ell_d: int, state: Tuple[int, int, int]) -> None:
        self._ensure()
        mapping = {"R": ell, "RU": ell_u, "RD": ell_d}
        for kind, val in mapping.items():
            val = int(np.clip(val, 0, self.max_spread))
            self.counts_uncond[kind][val] = self.counts_uncond[kind].get(val, 0) + 1
            self.counts_cond[kind].setdefault(state, {})
            self.counts_cond[kind][state][val] = self.counts_cond[kind][state].get(val, 0) + 1

    def prob_uncond(self, kind: str, ell: int, smooth: float = 1.0) -> float:
        c = self.counts_uncond.get(kind, {})
        total = sum(c.values()) + smooth * (self.max_spread + 1)
        return (c.get(ell, 0) + smooth) / total

    def prob_cond(self, kind: str, state: Tuple, ell: int, smooth: float = 1.0) -> float:
        c_state = self.counts_cond.get(kind, {}).get(state, {})
        if not c_state:
            return self.prob_uncond(kind, ell, smooth)
        total = sum(c_state.values()) + smooth * (self.max_spread + 1)
        return (c_state.get(ell, 0) + smooth) / total

    def tail_prob_ge(self, kind: str, state: Tuple, d: int, smooth: float = 1.0) -> float:
        return sum(self.prob_cond(kind, state, k, smooth) for k in range(d, self.max_spread + 1))

    def prob_mass(self, kind: str, state: Tuple, max_d: int, smooth: float = 1.0) -> np.ndarray:
        """P(exactly d spreads) for d = 0..max_d."""
        return np.array([self.prob_cond(kind, state, d, smooth) for d in range(max_d + 1)])


# ---------------------------------------------------------------------------
# AIAgent loader
# ---------------------------------------------------------------------------
def load_aiagent(exchange_dir: Path) -> pd.DataFrame:
    files = list(exchange_dir.glob("AIAgent*.csv"))
    if not files:
        raise FileNotFoundError(f"No AIAgent file in {exchange_dir}")
    df = pd.read_csv(files[0], header=None)
    df.columns = ["day", "hour", "minute", "price", "signal"]
    base = pd.Timestamp("1899-12-30")
    df["datetime"] = base + pd.to_timedelta(df["day"], unit="D")
    df["datetime"] += pd.to_timedelta(df["hour"], unit="h")
    df["datetime"] += pd.to_timedelta(df["minute"], unit="m")
    df = df.set_index("datetime").sort_index()
    return df


def signals_from_aiagent(ai: pd.DataFrame) -> pd.DataFrame:
    """Non-zero signals; side = sign(signal), strength = |signal|."""
    sig = ai[ai["signal"] != 0].copy()
    sig["side"] = np.sign(sig["signal"]).astype(int)
    sig["strength"] = sig["signal"].abs()
    return sig[["price", "signal", "side", "strength"]]


# ---------------------------------------------------------------------------
# Execution — applied rules: ePDF prob weights × vol regime distance
# ---------------------------------------------------------------------------
def vol_regime_from_state(state: Tuple[int, int, int]) -> int:
    """sig_bin ∈ {0,1,2} = low / medium / high volatility."""
    return int(state[1])


def resolve_execution_rules(
    state: Tuple[int, int, int],
    side: int,
    exchange_cal: Optional[Dict] = None,
    exchange_tuning: Optional[Dict] = None,
    tick: float = 0.01,
    exchange_name: str = "",
) -> Dict:
    """
    R3 base: vol regime (sig_bin). R4 overlay: trend + volume + exchange calibration.
    """
    vol_bin, sig_bin, trend_bin = int(state[0]), int(state[1]), int(state[2])
    rules = dict(EXECUTION_RULES[sig_bin])
    scale = rules["offset_scale"]
    shift = rules["offset_shift"]
    near_frac = rules["large_near_frac"]
    deep_boost = rules["deep_boost"]

    if exchange_cal:
        vol_mult = {0: 0.90, 1: 1.00, 2: 1.15}.get(vol_bin, 1.0)
        sig_mult = {0: 0.88, 1: 1.00, 2: 1.18}.get(sig_bin, 1.0)
        scale *= vol_mult * sig_mult

    if side > 0:  # buy — downtrend → hang lower (farther below open)
        if trend_bin == 0:
            scale *= 1.55
            shift += 5
            near_frac *= 0.82
        elif trend_bin == 2:
            scale *= 0.85
            shift = max(0, shift - 1)
    else:  # sell — uptrend → hang higher
        if trend_bin == 2:
            scale *= 1.55
            shift += 5
            near_frac *= 0.82
        elif trend_bin == 0:
            scale *= 0.85
            shift = max(0, shift - 1)

    if vol_bin == 2:  # high volume → expect larger range
        scale *= 1.10
        shift += 2
    elif vol_bin == 0:
        scale *= 0.92

    # R8: Buy + high vol → extra-deep ladder (benchmark anchor unchanged)
    if side > 0 and sig_bin == 2:
        ov = BUY_HIGH_VOL_OVERLAY
        scale *= ov["offset_scale_mult"]
        shift += ov["offset_shift_add"]
        near_frac *= ov["near_frac_mult"]
        deep_boost *= ov["deep_boost_mult"]
        rules["min_eff_ticks_buy"] = max(rules["min_eff_ticks_buy"], ov["min_eff_ticks_floor"])
        rules["small_deep_boost"] = rules.get("small_deep_boost", 0.2) + ov["small_deep_boost_add"]
        rules["max_levels_small"] = rules["max_levels_small"] + ov["max_levels_small_add"]
        rules["max_levels_large"] = rules["max_levels_large"] + ov["max_levels_large_add"]
        rules["fill_horizon_extra"] = rules["fill_horizon_extra"] + ov["fill_horizon_extra_add"]
        rules["buy_high_vol_deep"] = True
        rules["buy_depth_weight"] = ov["depth_weight"]
    elif side > 0 and sig_bin == 1:  # buy + med vol: moderate extra depth
        scale *= 1.12
        shift += 4
        rules["min_eff_ticks_buy"] = max(rules["min_eff_ticks_buy"], 12)
        near_frac *= 0.88
        if exchange_tuning:
            scale *= exchange_tuning.get("buy_med_vol_scale", 1.0)
            near_frac *= exchange_tuning.get("med_vol_near_frac_mult", 1.0)
    elif side < 0 and sig_bin == 1 and exchange_tuning:
        scale *= exchange_tuning.get("sell_med_vol_scale", 1.0)

    if exchange_tuning and exchange_cal and side > 0:
        pct = exchange_tuning.get("buy_min_depth_pct_of_price", 0.0)
        if pct > 0 and tick > 0:
            min_depth = int(pct * exchange_cal["median_open"] / tick)
            rules["min_eff_ticks_buy"] = max(rules["min_eff_ticks_buy"], min_depth)

    if exchange_tuning and side > 0 and sig_bin == 2:
        scale *= exchange_tuning.get("buy_high_vol_scale", 1.0)
    if exchange_tuning and side < 0 and sig_bin == 2:
        scale *= exchange_tuning.get("sell_high_vol_scale", 1.0)
    if exchange_tuning and vol_bin == 0:
        near_frac *= exchange_tuning.get("low_vol_near_frac_mult", 1.0)

    if exchange_name == "JPY - Japanese Yen" and side > 0 and sig_bin == 1:
        scale *= 1.35
        near_frac *= 0.75
        shift += 3

    rules["offset_scale"] = scale
    rules["offset_shift"] = int(shift)
    rules["large_near_frac"] = float(np.clip(near_frac, 0.15, 0.85))
    rules["deep_boost"] = deep_boost * (1.15 if sig_bin == 2 and side < 0 else 1.0)
    if side > 0 and sig_bin == 2:
        rules["deep_boost"] = deep_boost
    return rules


def effective_offset(d: int, rules: Dict, side: int, ell_divisor: float = 1.0) -> int:
    """Map compressed ePDF level d → price ticks from benchmark (× ell_divisor)."""
    eff_c = int(round(d * rules["offset_scale"]) + rules["offset_shift"])
    floor = rules["min_eff_ticks_buy"] if side > 0 else rules["min_eff_ticks_sell"]
    div = max(1.0, float(ell_divisor))
    eff = int(eff_c * div)
    if d > 0:
        eff = max(eff, floor)
    return max(0, eff)


def limit_price_from_benchmark(benchmark: float, side: int, eff_d: int, tick: float) -> float:
    """
    All limits are vs benchmark (bar open) only — not vs AIAgent.
    Buy:  limit = open - eff_d * tick   (below open → buy cheaper)
    Sell: limit = open + eff_d * tick   (above open → sell higher)
    """
    return benchmark - side * eff_d * tick


def build_prob_weighted_slices(
    epdf: EPDF,
    state: Tuple[int, int, int],
    side: int,
    qty: float,
    is_large: bool,
    exchange_cal: Optional[Dict] = None,
    exchange_tuning: Optional[Dict] = None,
    tick: float = 0.01,
) -> Tuple[List[Tuple[int, float]], Dict, int]:
    """
    R1: Slice size at spread level d ∝ conditional ePDF mass P(R^D=d) or P(R^U=d).
    R2: Vol regime controls near/deep split, level cap, and deep-book boost.
    R4: Large parent orders split near (high-P) vs deep (farther) buckets.
    Returns (slices with base offsets d, rules, vol_regime).
    """
    vol_regime = vol_regime_from_state(state)
    exchange_name = exchange_cal.get("exchange_name", "") if exchange_cal else ""
    rules = resolve_execution_rules(
        state, side, exchange_cal, exchange_tuning, tick, exchange_name
    )
    kind = "RD" if side > 0 else "RU"
    max_d = rules["max_levels_large"] if is_large else rules["max_levels_small"]
    probs = epdf.prob_mass(kind, state, max_d)
    if probs.sum() <= 0:
        probs = np.ones(max_d + 1) / (max_d + 1)

    active = [d for d in range(max_d + 1) if probs[d] >= MIN_LEVEL_PROB]
    if not active:
        active = list(range(min(6, max_d + 1)))
    # Buy + high vol: avoid parking size at d=0 (open)
    if side > 0 and rules.get("buy_high_vol_deep"):
        active = [d for d in active if d > 0] or list(range(1, min(8, max_d + 1)))
    active = sorted(set(active))

    exp_d = float(np.sum(np.arange(max_d + 1) * probs) / probs.sum())
    near_frac = rules["large_near_frac"]
    deep_boost = rules["deep_boost"]
    small_boost = rules["small_deep_boost"]

    if is_large:
        near_cut = int(max(1, min(np.ceil(exp_d * rules["offset_scale"] * 1.1), max_d - 2)))
        near_levels = [d for d in active if d <= near_cut]
        deep_levels = [d for d in active if d > near_cut]
        if not deep_levels:
            deep_levels = list(range(near_cut + 1, min(near_cut + 12, max_d + 1)))
        if side > 0 and rules.get("buy_high_vol_deep"):
            min_deep = BUY_HIGH_VOL_OVERLAY["force_min_deep_levels"]
            if len(deep_levels) < min_deep:
                deep_levels = list(range(near_cut + 1, max_d + 1))

        w_near = np.array([probs[d] for d in near_levels], dtype=float)
        w_deep = np.array(
            [
                probs[d]
                * (1.0 + deep_boost * d)
                * (1.0 + (0.25 * d if rules.get("buy_high_vol_deep") else 0.0))
                for d in deep_levels
            ],
            dtype=float,
        )
        if w_near.sum() <= 0:
            w_near = np.ones(len(near_levels))
        if w_deep.sum() <= 0:
            w_deep = np.ones(len(deep_levels))

        q_near = qty * near_frac
        q_deep = qty * (1.0 - near_frac)
        slices: List[Tuple[int, float]] = []
        for d, w in zip(near_levels, w_near / w_near.sum()):
            slices.append((int(d), q_near * float(w)))
        for d, w in zip(deep_levels, w_deep / w_deep.sum()):
            slices.append((int(d), q_deep * float(w)))
    else:
        w = np.array([probs[d] for d in active], dtype=float)
        depth_w = rules.get("buy_depth_weight", 0.26 if side > 0 else 0.22)
        if side < 0:
            depth_w = 0.22
        w *= np.array([1.0 + small_boost * d + depth_w * d for d in active], dtype=float)
        w /= w.sum()
        slices = [(int(d), qty * float(wi)) for d, wi in zip(active, w)]

    total = sum(q for _, q in slices)
    cap_frac = rules["max_frac_at_benchmark"]
    if total > 0:
        at_zero = sum(q for d, q in slices if d == 0)
        cap = cap_frac * total
        if at_zero > cap:
            excess = at_zero - cap
            slices = [(d, q) for d, q in slices if d != 0]
            if slices:
                w = np.array([q for _, q in slices], dtype=float)
                w += excess * (w / w.sum())
                slices = [(d, float(wi)) for (d, _), wi in zip(slices, w)]
            else:
                slices = [(1, total)]
        merged: Dict[int, float] = {}
        for d, q in slices:
            merged[d] = merged.get(d, 0.0) + q
        slices = sorted(merged.items(), key=lambda x: x[0])

    return slices, rules, vol_regime


def bar_index_for_signal(feat: pd.DataFrame, t_signal: pd.Timestamp, tau_min: int) -> int:
    """τ-bar index j with feat.index[j] <= t_signal < feat.index[j] + tau (no future bar)."""
    if len(feat) == 0:
        return -1
    j = int(feat.index.searchsorted(t_signal, side="right") - 1)
    if j < 0:
        return -1
    while j + 1 < len(feat) and feat.index[j + 1] <= t_signal:
        j += 1
    t0 = feat.index[j]
    if t_signal >= t0 + pd.Timedelta(minutes=tau_min):
        return -1
    return j


def has_1min_at(df_1min: pd.DataFrame, t_signal: pd.Timestamp, max_gap_min: int = 5) -> bool:
    """Require a 1-min bar at or just before signal time (no forward fill)."""
    idx = int(df_1min.index.searchsorted(t_signal, side="right") - 1)
    if idx < 0:
        return False
    return (t_signal - df_1min.index[idx]) <= pd.Timedelta(minutes=max_gap_min)


def simulate_limit_execution(
    bars: pd.DataFrame,
    side: int,
    qty: float,
    tick: float,
    epdf: EPDF,
    state: Tuple[int, int, int],
    bar_idx: int,
    exchange_cal: Optional[Dict] = None,
    exchange_tuning: Optional[Dict] = None,
    fill_start_idx: Optional[int] = None,
    max_horizon_bars: Optional[int] = None,
) -> Dict:
    """
    Execution uses benchmark = open of τ-bar `bar_idx` (known at bar start).
    Fills only on bars fill_start_idx onward (default bar_idx+1 → no same-bar high/low).
    """
    if bar_idx < 0 or bar_idx >= len(bars):
        return {
            "filled": 0.0,
            "avg_price": np.nan,
            "benchmark": np.nan,
            "slippage_ticks": np.nan,
            "n_levels": 0,
            "is_large": False,
            "vol_regime": 1,
        }

    is_large = qty >= LARGE_ORDER_THRESHOLD
    ell_div = exchange_cal["ell_divisor"] if exchange_cal else 1.0
    slices, rules, vol_regime = build_prob_weighted_slices(
        epdf, state, side, qty, is_large, exchange_cal, exchange_tuning, tick
    )
    base_horizon = FILL_HORIZON_LARGE if is_large else FILL_HORIZON_SMALL
    if max_horizon_bars is None:
        max_horizon_bars = base_horizon + rules["fill_horizon_extra"]

    if fill_start_idx is None:
        fill_start_idx = bar_idx + 1
    benchmark = float(bars["open"].iloc[bar_idx])
    slices.sort(key=lambda x: x[0])

    filled = 0.0
    cost = 0.0
    filled_by_level: Dict[int, float] = {}
    filled_limit_prices: List[float] = []

    for d, q in slices:
        if q <= 1e-9:
            continue
        eff_d = effective_offset(d, rules, side, ell_div)
        limit_p = limit_price_from_benchmark(benchmark, side, eff_d, tick)
        for j in range(fill_start_idx, min(fill_start_idx + max_horizon_bars, len(bars))):
            row = bars.iloc[j]
            hit = (side > 0 and row["low"] <= limit_p) or (side < 0 and row["high"] >= limit_p)
            if hit:
                filled += q
                cost += q * limit_p
                filled_by_level[eff_d] = filled_by_level.get(eff_d, 0.0) + q
                filled_limit_prices.append(limit_p)
                break

    remainder = max(0.0, qty - filled)
    if remainder > 0:
        # R7: remainder at best limit seen (buy: lowest fill; sell: highest), else benchmark
        if filled_limit_prices:
            rem_price = min(filled_limit_prices) if side > 0 else max(filled_limit_prices)
        else:
            rem_price = benchmark
        filled += remainder
        cost += remainder * rem_price

    avg_price = cost / filled if filled > 0 else np.nan
    slippage_ticks = side * (benchmark - avg_price) / tick if filled > 0 else np.nan

    return {
        "filled": filled,
        "avg_price": avg_price,
        "benchmark": benchmark,
        "slippage_ticks": slippage_ticks,
        "n_levels": len(slices),
        "filled_by_level": filled_by_level,
        "is_large": is_large,
        "vol_regime": vol_regime,
        "vol_rule": rules["name"],
    }


def backtest_vs_aiagent_walkforward(
    bars: pd.DataFrame,
    feat: pd.DataFrame,
    signals: pd.DataFrame,
    tick: float,
    tau_min: int,
    df_1min: Optional[pd.DataFrame] = None,
    exchange_cal: Optional[Dict] = None,
    exchange_tuning: Optional[Dict] = None,
    warmup: int = EPDF_WARMUP,
) -> pd.DataFrame:
    """
    Strict walk-forward (no future information):
    - Signal → τ-bar j that contains signal time (never a later bar).
    - ePDF at signal uses completed bars warmup .. j-1 only.
    - benchmark = open[j]; fills on bars j+1 onward only.
    - Skip signals with no 1-min OHLC within 5 min (backward lookup only).
    """
    epdf = EPDF()
    j_epdf_next = warmup
    records = []
    n_skipped = {"warmup": 0, "no_bar": 0, "no_1min": 0}

    for t_signal, row in signals.sort_index().iterrows():
        j = bar_index_for_signal(feat, pd.Timestamp(t_signal), tau_min)
        if j < warmup:
            n_skipped["warmup"] += 1
            continue
        if j < 0:
            n_skipped["no_bar"] += 1
            continue
        if df_1min is not None and not has_1min_at(df_1min, pd.Timestamp(t_signal)):
            n_skipped["no_1min"] += 1
            continue

        while j_epdf_next < j:
            if j_epdf_next >= warmup:
                epdf.update(
                    int(feat["ell"].iloc[j_epdf_next]),
                    int(feat["ell_u"].iloc[j_epdf_next]),
                    int(feat["ell_d"].iloc[j_epdf_next]),
                    feat["state"].iloc[j_epdf_next],
                )
            j_epdf_next += 1

        state = feat["state"].iloc[j]
        st = tuple(int(x) for x in state) if isinstance(state, tuple) else (
            int(feat["vol_bin"].iloc[j]),
            int(feat["sig_bin"].iloc[j]),
            int(feat["trend_bin"].iloc[j]),
        )
        side = int(row["side"])
        qty = float(max(1.0, row["strength"]))
        ai_price = float(row["price"])
        t_bar = feat.index[j]

        strat = simulate_limit_execution(
            bars,
            side,
            qty,
            tick,
            epdf,
            st,
            bar_idx=j,
            exchange_cal=exchange_cal,
            exchange_tuning=exchange_tuning,
            fill_start_idx=j + 1,
        )
        bench_p = strat["benchmark"]
        avg_p = strat["avg_price"]
        if np.isfinite(avg_p):
            pnl_vs_bench = side * (bench_p - avg_p) * qty
            pnl_vs_ai = side * (ai_price - avg_p) * qty
            pnl_vs_ai_net = side * ai_price * qty - side * avg_p * qty
        else:
            pnl_vs_bench = pnl_vs_ai = pnl_vs_ai_net = np.nan

        records.append(
            {
                "datetime": t_signal,
                "bar_time": t_bar,
                "signal": int(row["signal"]),
                "side": side,
                "qty": qty,
                "is_large": strat["is_large"],
                "vol_regime": strat["vol_regime"],
                "vol_rule": strat["vol_rule"],
                "n_levels": strat["n_levels"],
                "aiagent_price": ai_price,
                "filled": strat["filled"],
                "fill_rate": strat["filled"] / qty if qty > 0 else 0.0,
                "avg_price": avg_p,
                "benchmark": bench_p,
                "slippage_ticks": strat["slippage_ticks"],
                "pnl_vs_benchmark": pnl_vs_bench,
                "pnl_vs_aiagent": pnl_vs_ai,
                "pnl_beat_ai": pnl_vs_ai_net,
            }
        )

    bt = pd.DataFrame(records)
    bt.attrs["skipped"] = n_skipped
    return bt


def build_rules_document(
    exchange: str, tick: float, tau_min: int, exchange_cal: Optional[Dict] = None
) -> Dict:
    return {
        "exchange": exchange,
        "tick": tick,
        "tau_min": tau_min,
        "exchange_calibration": exchange_cal,
        "exchange_tuning": EXCHANGE_TUNING.get(exchange, {}),
        "no_lookahead_guarantees": {
            "ewma": "uses eta[j-1] only (Algorithm 1)",
            "state_bins": "tertiles from history strictly before bar j; trend uses close[j-1]-close[j-2]",
            "epdf_at_signal": "counts from completed bars warmup..j-1 only",
            "benchmark": "open of τ-bar j containing signal time (bar left edge)",
            "signal_bar_map": "j where bar_start <= t_signal < bar_start + tau (no future bar)",
            "limit_fills": "high/low checked from bar j+1 onward only (not same bar as signal)",
            "ohlc_filter": "skip signal if no 1-min bar within 5 min backward",
            "aiagent_price": "NOT used for order placement; only post-hoc PnL comparison",
        },
        "benchmark_anchor": "bar open",
        "buy_limit": "open - eff_d * tick",
        "sell_limit": "open + eff_d * tick",
        "remainder_fill": "best filled limit if any, else benchmark open",
        "backtest_vs_ai": "pnl_vs_aiagent = side * (ai_price - avg_fill) * qty",
        "vol_regime_key": "state = (vol_bin, sig_bin, trend_bin)",
        "trend_overlay": "buy+downtrend / sell+uptrend → farther",
        "buy_high_vol_overlay": BUY_HIGH_VOL_OVERLAY,
        "rules_by_regime": EXECUTION_RULES,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_exchange(exchange: str) -> Dict:
    exchange_dir = DATA_ROOT / exchange
    tick = MARKET_TICK.get(exchange, 0.01)
    out_dir = OUTPUT_ROOT / exchange
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}\nExchange: {exchange}  tick={tick}\n{'='*60}")

    # 1) Merge contracts by volume roll
    df_1min, roll_times = merge_exchange_by_volume(exchange_dir)
    print(f"Stitched 1-min bars: {len(df_1min):,}  [{df_1min.index.min()} -> {df_1min.index.max()}]")
    if roll_times:
        print("Roll schedule:")
        for a, b, t in roll_times:
            print(f"  {a} -> {b} at {t}")

    df_1min.to_csv(out_dir / "stitched_1min.csv")
    roll_df = pd.DataFrame(roll_times, columns=["from", "to", "roll_time"])
    roll_df.to_csv(out_dir / "roll_schedule.csv", index=False)

    # 2) Missing-bin analysis
    missing = analyze_missing_bins(df_1min)
    tau = select_tau(missing)
    print("\nMissing-bin summary (1-min obs per tau-wide bin, missing if <3):")
    print(missing.to_string(index=False))
    print(f"\nSelected holding time tau = {tau} minutes")

    missing.to_csv(out_dir / "missing_bin_summary.csv", index=False)

    # 3) tau bars + exchange calibration (normalize range for ePDF)
    bars = make_tau_bars(df_1min, tau)
    exchange_cal = compute_exchange_calibration(bars, tick)
    exchange_cal["exchange_name"] = exchange
    exchange_tuning = EXCHANGE_TUNING.get(exchange, {})
    print(
        f"Exchange calibration: ell_divisor={exchange_cal['ell_divisor']:.1f} "
        f"(median ell raw={exchange_cal['median_ell_raw']:.0f} → target {TARGET_MEDIAN_ELL})"
    )
    feat = build_features(bars, tick, ell_divisor=exchange_cal["ell_divisor"])
    feat.to_csv(out_dir / f"features_tau{tau}.csv")

    rules_doc = build_rules_document(exchange, tick, tau, exchange_cal)
    with open(out_dir / "execution_rules.json", "w") as f:
        json.dump(rules_doc, f, indent=2)

    # 4) AIAgent backtest (walk-forward ePDF built inside backtest)
    ai = load_aiagent(exchange_dir)
    signals = signals_from_aiagent(ai)
    signals = signals[(signals.index >= feat.index[EPDF_WARMUP]) & (signals.index <= feat.index[-1])]
    print(f"\nAIAgent non-zero signals in range: {len(signals):,}")

    bt = backtest_vs_aiagent_walkforward(
        bars, feat, signals, tick, tau, df_1min=df_1min,
        exchange_cal=exchange_cal, exchange_tuning=exchange_tuning,
    )
    skipped = bt.attrs.get("skipped", {})
    if skipped:
        print(f"Signals skipped (no-lookahead filters): {skipped}")

    # Final ePDF snapshot (full sample, for diagnostics only)
    epdf = EPDF()
    for j in range(EPDF_WARMUP, len(feat)):
        epdf.update(
            int(feat["ell"].iloc[j]),
            int(feat["ell_u"].iloc[j]),
            int(feat["ell_d"].iloc[j]),
            feat["state"].iloc[j],
        )
    uncond_r = {k: epdf.counts_uncond.get("R", {}).get(k, 0) for k in range(21)}
    pd.Series(uncond_r, name="count").to_csv(out_dir / "epdf_R_uncond_top20.csv")
    bt.to_csv(out_dir / "backtest_trades.csv", index=False)

    buy_bt = bt[bt["side"] == 1] if len(bt) else bt
    sell_bt = bt[bt["side"] == -1] if len(bt) else bt

    summary = {
        "exchange": exchange,
        "tick": tick,
        "tau_min": tau,
        "exchange_calibration": exchange_cal,
        "n_1min": len(df_1min),
        "n_tau_bars": len(bars),
        "n_signals": len(signals),
        "n_trades_simulated": len(bt),
        "signals_skipped": skipped if skipped else {},
        "mean_fill_rate": float(bt["fill_rate"].mean()) if len(bt) else None,
        "median_slippage_ticks": float(bt["slippage_ticks"].median()) if len(bt) else None,
        "mean_slippage_ticks": float(bt["slippage_ticks"].mean()) if len(bt) else None,
        "pct_positive_slippage": float((bt["slippage_ticks"] > 0).mean() * 100) if len(bt) else None,
        "total_pnl_vs_benchmark": float(bt["pnl_vs_benchmark"].sum()) if len(bt) else None,
        "total_pnl_vs_aiagent": float(bt["pnl_vs_aiagent"].sum()) if len(bt) else None,
        "total_pnl_beat_ai": float(bt["pnl_beat_ai"].sum()) if len(bt) else None,
        "buy_pnl_vs_aiagent": float(buy_bt["pnl_vs_aiagent"].sum()) if len(buy_bt) else None,
        "sell_pnl_vs_aiagent": float(sell_bt["pnl_vs_aiagent"].sum()) if len(sell_bt) else None,
        "buy_pct_beat_ai": float((buy_bt["pnl_beat_ai"] > 0).mean() * 100) if len(buy_bt) else None,
        "sell_pct_beat_ai": float((sell_bt["pnl_beat_ai"] > 0).mean() * 100) if len(sell_bt) else None,
        "pct_trades_beat_ai": float((bt["pnl_beat_ai"] > 0).mean() * 100) if len(bt) else None,
        "large_order_pct_beat_ai": float(
            (bt.loc[bt["is_large"], "pnl_beat_ai"] > 0).mean() * 100
        )
        if len(bt) and bt["is_large"].any()
        else None,
        "missing_bin_summary": missing.to_dict(orient="records"),
        "roll_times": [(a, b, str(t)) for a, b, t in roll_times],
    }
    with open(out_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n--- Backtest (anchor=bar open, ePDF prob slices; compare PnL vs AIAgent) ---")
    if len(bt):
        print(f"Trades simulated:       {len(bt):,}")
        print(f"Mean fill rate:         {bt['fill_rate'].mean():.2%}")
        print(f"Mean slippage vs open:  {bt['slippage_ticks'].mean():.3f} ticks  (+ = better)")
        print(f"Sum PnL vs benchmark:   {bt['pnl_vs_benchmark'].sum():.4f}")
        print(f"Sum PnL vs AIAgent:     {bt['pnl_vs_aiagent'].sum():.4f}  (+ = better avg than AI)")
        print(f"Sum PnL beat AI (net):  {bt['pnl_beat_ai'].sum():.4f}")
        print(f"% trades beat AI:       {(bt['pnl_beat_ai'] > 0).mean():.2%}")
        if bt["is_large"].any():
            lg = bt[bt["is_large"]]
            print(f"Large orders (qty>={LARGE_ORDER_THRESHOLD}): {len(lg):,}  beat AI: {(lg['pnl_beat_ai']>0).mean():.2%}")
    else:
        print("No trades in backtest range.")

    return summary


def list_exchanges() -> List[str]:
    """All data subdirs that have OHLC + AIAgent files."""
    out = []
    for d in sorted(DATA_ROOT.iterdir()):
        if not d.is_dir():
            continue
        has_ohlc = any(
            f.suffix == ".csv" and not f.name.lower().startswith("aiagent") for f in d.glob("*.csv")
        )
        has_ai = any(f.name.lower().startswith("aiagent") for f in d.glob("*.csv"))
        if has_ohlc and has_ai:
            out.append(d.name)
    return out


def export_global_rules(out_dir: Path) -> None:
    """Single rules reference used for every exchange."""
    rules_doc = {
        "description": "Execution vs benchmark only; AIAgent used only in backtest PnL comparison",
        "benchmark_anchor": "bar open",
        "buy_limit": "open - eff_d * tick",
        "sell_limit": "open + eff_d * tick",
        "remainder_fill": "best filled limit if any, else benchmark open",
        "backtest_vs_ai": "pnl_vs_aiagent = side * (ai_price - avg_fill) * qty  (+ = beat AI)",
        "vol_regime_key": "state = (vol_bin, sig_bin, trend_bin)",
        "trend_overlay": "buy+downtrend / sell+uptrend → farther",
        "buy_high_vol_overlay": BUY_HIGH_VOL_OVERLAY,
        "rules_by_regime": EXECUTION_RULES,
        "market_ticks": MARKET_TICK,
    }
    with open(out_dir / "execution_rules_all_exchanges.json", "w") as f:
        json.dump(rules_doc, f, indent=2)


def run_all_exchanges() -> pd.DataFrame:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    export_global_rules(OUTPUT_ROOT)

    exchanges = list_exchanges()
    print(f"Running {len(exchanges)} exchanges: {exchanges}")
    rows = []
    errors = []
    for ex in exchanges:
        try:
            s = run_exchange(ex)
            rows.append({k: v for k, v in s.items() if k not in ("missing_bin_summary", "roll_times")})
        except Exception as e:
            errors.append({"exchange": ex, "error": str(e)})
            print(f"FAILED {ex}: {e}")

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUTPUT_ROOT / "all_exchanges_summary.csv", index=False)

    if errors:
        pd.DataFrame(errors).to_csv(OUTPUT_ROOT / "all_exchanges_errors.csv", index=False)

    # Compact comparison table for benchmark vs AI
    if len(summary_df):
        cols = [
            "exchange",
            "tick",
            "tau_min",
            "n_trades_simulated",
            "mean_slippage_ticks",
            "total_pnl_vs_benchmark",
            "total_pnl_vs_aiagent",
            "total_pnl_beat_ai",
            "buy_pnl_vs_aiagent",
            "sell_pnl_vs_aiagent",
            "pct_trades_beat_ai",
            "buy_pct_beat_ai",
            "sell_pct_beat_ai",
        ]
        comp = summary_df[[c for c in cols if c in summary_df.columns]].copy()
        comp["beat_ai_overall"] = comp["total_pnl_vs_aiagent"] > 0
        comp.to_csv(OUTPUT_ROOT / "all_exchanges_benchmark_vs_ai.csv", index=False)

        print("\n" + "=" * 72)
        print("ALL EXCHANGES — Benchmark vs AIAgent (cumulative PnL)")
        print("=" * 72)
        print(comp.to_string(index=False))
        print(f"\nTotal PnL vs benchmark: {comp['total_pnl_vs_benchmark'].sum():,.2f}")
        print(f"Total PnL vs AIAgent:    {comp['total_pnl_vs_aiagent'].sum():,.2f}")

    return summary_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exchange", default=None, help="Single exchange subfolder under data/")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run every exchange under data/ and write all_exchanges_summary.csv",
    )
    args = parser.parse_args()
    if args.all:
        run_all_exchanges()
    elif args.exchange:
        run_exchange(args.exchange)
    else:
        run_exchange("Gold")


if __name__ == "__main__":
    main()
