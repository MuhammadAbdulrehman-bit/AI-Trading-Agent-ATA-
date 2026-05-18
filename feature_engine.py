"""
feature_engine.py
-----------------
Computes technical indicators from raw MT5 OHLCV bars.

Input  : numpy structured array from mt5.copy_rates_from_pos()
Output : dict of named float values + a pandas DataFrame with all columns

Indicators computed
-------------------
  Trend   : EMA_9, EMA_21, EMA_50, EMA_200
  Momentum: RSI_14
  MACD    : MACD_line, MACD_signal, MACD_hist
  Vol     : ATR_14
  Bands   : BB_upper, BB_mid, BB_lower, BB_width, BB_pct_b
  Extra   : candle_body, candle_range, volume_ratio (vs 20-bar avg)
"""

import numpy as np
import pandas as pd
from typing import Any


# ─────────────────────────── helpers ────────────────────────────────────────

def _to_df(bars: Any) -> pd.DataFrame:
    """Convert MT5 numpy structured array → clean DataFrame."""
    df = pd.DataFrame(bars)
    df.rename(columns={
        "time":   "timestamp",
        "open":   "open",
        "high":   "high",
        "low":    "low",
        "close":  "close",
        "tick_volume": "volume",
    }, inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df.set_index("timestamp", inplace=True)
    return df[["open", "high", "low", "close", "volume"]].copy()


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series,
          fast: int = 12, slow: int = 26, signal: int = 9
          ) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast   = _ema(close, fast)
    ema_slow   = _ema(close, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    histogram   = macd_line - signal_line
    return macd_line, signal_line, histogram


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, prev_close = df["high"], df["low"], df["close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False).mean()


def _bollinger(close: pd.Series,
               period: int = 20, num_std: float = 2.0
               ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    mid    = close.rolling(period).mean()
    std    = close.rolling(period).std()
    upper  = mid + num_std * std
    lower  = mid - num_std * std
    width  = (upper - lower) / mid          # normalised band width
    pct_b  = (close - lower) / (upper - lower).replace(0, np.nan)
    return upper, mid, lower, width, pct_b


# ─────────────────────────── main function ───────────────────────────────────

def compute_features(bars: Any,
                     min_bars: int = 50
                     ) -> dict:
    """
    Parameters
    ----------
    bars     : numpy structured array returned by mt5.copy_rates_from_pos()
    min_bars : minimum bars required (raise if fewer)

    Returns
    -------
    {
        "df"      : pd.DataFrame  — full history with all indicator columns
        "latest"  : dict          — most-recent bar's indicator values (floats)
        "signals" : dict          — simple derived signals (see below)
    }

    Signals dict keys
    -----------------
    trend_up        : bool  — price above EMA_50
    ema_stack_bull  : bool  — EMA_9 > EMA_21 > EMA_50 (bullish stack)
    rsi_zone        : str   — "oversold" | "overbought" | "neutral"
    macd_cross      : str   — "bullish" | "bearish" | "none" (crossover on last bar)
    bb_squeeze      : bool  — BB width in lowest 20% of its own 50-bar range
    momentum        : str   — "strong_bull" | "bull" | "bear" | "strong_bear" | "neutral"
    """
    if len(bars) < min_bars:
        raise ValueError(
            f"Need at least {min_bars} bars, got {len(bars)}. "
            "Increase copy_rates_from_pos count."
        )

    df = _to_df(bars)

    # ── EMAs ──────────────────────────────────────────────────────────────────
    df["ema_9"]   = _ema(df["close"], 9)
    df["ema_21"]  = _ema(df["close"], 21)
    df["ema_50"]  = _ema(df["close"], 50)
    df["ema_200"] = _ema(df["close"], 200)

    # ── RSI ───────────────────────────────────────────────────────────────────
    df["rsi_14"] = _rsi(df["close"], 14)

    # ── MACD ──────────────────────────────────────────────────────────────────
    df["macd_line"], df["macd_signal"], df["macd_hist"] = _macd(df["close"])

    # ── ATR ───────────────────────────────────────────────────────────────────
    df["atr_14"] = _atr(df, 14)

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    (df["bb_upper"], df["bb_mid"],
     df["bb_lower"], df["bb_width"],
     df["bb_pct_b"]) = _bollinger(df["close"])

    # ── Candle metrics ────────────────────────────────────────────────────────
    df["candle_body"]  = (df["close"] - df["open"]).abs()
    df["candle_range"] = df["high"] - df["low"]

    # ── Volume ratio (current vol vs 20-bar SMA) ──────────────────────────────
    df["vol_sma20"]    = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / df["vol_sma20"].replace(0, np.nan)

    # ─────────────────────── latest snapshot ─────────────────────────────────
    last = df.iloc[-1]
    prev = df.iloc[-2]

    latest = {k: round(float(v), 6) for k, v in last.items()}

    # ─────────────────────── derived signals ─────────────────────────────────
    rsi = latest["rsi_14"]
    if rsi <= 30:
        rsi_zone = "oversold"
    elif rsi >= 70:
        rsi_zone = "overbought"
    else:
        rsi_zone = "neutral"

    # MACD cross: histogram flipped sign on the last bar
    macd_cross = "none"
    if float(prev["macd_hist"]) < 0 < float(last["macd_hist"]):
        macd_cross = "bullish"
    elif float(prev["macd_hist"]) > 0 > float(last["macd_hist"]):
        macd_cross = "bearish"

    # BB squeeze: current width in bottom 20% of recent 50-bar range
    bb_width_series = df["bb_width"].dropna().tail(50)
    bb_squeeze = bool(
        latest["bb_width"] <= bb_width_series.quantile(0.20)
    )

    # Momentum composite
    bull_score = sum([
        rsi > 50,
        latest["macd_hist"] > 0,
        latest["ema_9"] > latest["ema_21"],
        latest["close"] > latest["ema_50"],
    ])
    if bull_score == 4:
        momentum = "strong_bull"
    elif bull_score == 3:
        momentum = "bull"
    elif bull_score == 1:
        momentum = "bear"
    elif bull_score == 0:
        momentum = "strong_bear"
    else:
        momentum = "neutral"

    signals = {
        "trend_up":       bool(latest["close"] > latest["ema_50"]),
        "ema_stack_bull": bool(latest["ema_9"] > latest["ema_21"] > latest["ema_50"]),
        "rsi_zone":       rsi_zone,
        "macd_cross":     macd_cross,
        "bb_squeeze":     bb_squeeze,
        "momentum":       momentum,
    }

    return {"df": df, "latest": latest, "signals": signals}


# ─────────────────────────── quick test ─────────────────────────────────────

if __name__ == "__main__":
    import MetaTrader5 as mt5
    import os
    import time
    from dotenv import load_dotenv

    load_dotenv()

    mt5.initialize()
    mt5.login(
        int(os.getenv("MT5_LOGIN")),
        password=os.getenv("MT5_PASSWORD"),
        server=os.getenv("MT5_SERVER"),
    )
    time.sleep(5)

    SYMBOL = "EURUSDm"
    mt5.symbol_select(SYMBOL, True)
    time.sleep(1)

    # Fetch 300 bars so EMA_200 has enough warmup
    bars = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 0, 300)
    mt5.shutdown()

    result  = compute_features(bars)
    latest  = result["latest"]
    signals = result["signals"]

    print("\n── Latest indicator values ──────────────────────────────")
    for k, v in latest.items():
        print(f"  {k:<18} {v}")

    print("\n── Derived signals ──────────────────────────────────────")
    for k, v in signals.items():
        print(f"  {k:<18} {v}")

    print("\n── DataFrame tail (last 3 rows) ─────────────────────────")
    cols = ["close", "ema_9", "ema_21", "rsi_14",
            "macd_hist", "atr_14", "bb_pct_b", "volume_ratio"]
    print(result["df"][cols].tail(3).to_string())