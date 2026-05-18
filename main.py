from connector import connect, get_snapshot, disconnect
from feature_engine import compute_features

connect()
snap   = get_snapshot("EURUSDm")
result = compute_features(snap["bars"])

latest  = result["latest"]
signals = result["signals"]
df      = result["df"]

disconnect()

# ── Print output ──────────────────────────────────────────────────
print("\n── Account snapshot ─────────────────────────────────────")
print(f"  Balance:      {snap['balance']}")
print(f"  Equity:       {snap['equity']}")
print(f"  Spread:       {snap['spread_pips']} pips")
print(f"  Open trades:  {snap['open_positions']}")

print("\n── Latest indicator values ──────────────────────────────")
for k, v in latest.items():
    print(f"  {k:<18} {v}")

print("\n── Derived signals ──────────────────────────────────────")
for k, v in signals.items():
    print(f"  {k:<18} {v}")

print("\n── Last 3 bars with indicators ──────────────────────────")
cols = ["close", "ema_9", "ema_21", "rsi_14",
        "macd_hist", "atr_14", "bb_pct_b", "volume_ratio"]
print(df[cols].tail(3).to_string())