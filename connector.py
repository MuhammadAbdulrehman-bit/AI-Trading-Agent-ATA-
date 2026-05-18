import MetaTrader5 as mt5
import os
import time
from dotenv import load_dotenv

load_dotenv()

def connect():
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    
    login = int(os.getenv("MT5_LOGIN"))
    password = os.getenv("MT5_PASSWORD")
    server = os.getenv("MT5_SERVER")

    if not mt5.login(login, password=password, server=server):
        raise RuntimeError(f"MT5 login failed: {mt5.last_error()}")

    # ✅ FIX 1: Give terminal more time to fully sync after login
    print("Waiting for terminal to sync...")
    time.sleep(5)

    info = mt5.account_info()
    if info is None:
        raise RuntimeError(f"Could not get account info: {mt5.last_error()}")
    
    print(f"Connected — Balance: {info.balance} {info.currency} | Leverage: 1:{info.leverage}")
    return info


def find_symbol(base="XAUUSDm"):
    """
    ✅ FIX 2: Fuzzy-find the correct broker symbol name.
    Brokers often add suffixes like 'm', '.', '_i', etc.
    """
    # First try exact match
    all_symbols = mt5.symbols_get()
    if all_symbols is None:
        raise RuntimeError(f"Could not fetch symbol list: {mt5.last_error()}")

    symbol_names = [s.name for s in all_symbols]
    
    # Exact match
    if base in symbol_names:
        return base
    
    # Fuzzy: find anything that starts with base
    candidates = [s for s in symbol_names if s.startswith(base)]
    if candidates:
        print(f"Exact symbol '{base}' not found. Using '{candidates[0]}' (candidates: {candidates})")
        return candidates[0]
    
    raise RuntimeError(
        f"No symbol matching '{base}' found on this broker.\n"
        f"Available symbols sample: {symbol_names[:20]}"
    )


def get_snapshot(symbol="EURUSD"):
    # ✅ FIX 2: Resolve actual broker symbol name first
    symbol = find_symbol(symbol)

    # ✅ FIX 3: select + verify with longer backoff
    selected = False
    for attempt in range(8):
        if mt5.symbol_select(symbol, True):
            time.sleep(1)  # brief pause after select for quote to arrive
            # verify we can actually get a tick
            tick = mt5.symbol_info_tick(symbol)
            if tick is not None and tick.bid > 0:
                selected = True
                break
        wait = (attempt + 1) * 2
        print(f"Symbol select attempt {attempt+1} failed, waiting {wait}s...")
        time.sleep(wait)

    if not selected:
        # ✅ FIX 4: Helpful diagnosis instead of a raw crash
        term_info = mt5.terminal_info()
        is_connected = term_info.connected if term_info else "unknown"
        raise RuntimeError(
            f"Could not get live tick for '{symbol}' after 8 attempts.\n"
            f"  Terminal connected: {is_connected}\n"
            f"  Last error: {mt5.last_error()}\n"
            f"  Likely causes: market is closed (weekend/holiday), "
            f"symbol not subscribed in Market Watch, or broker is offline."
        )

    rates     = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, 100)
    positions = mt5.positions_get()
    account   = mt5.account_info()
    sym_info  = mt5.symbol_info(symbol)

    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No rate history returned for {symbol}: {mt5.last_error()}")

    spread_pips = (tick.ask - tick.bid) / sym_info.point / 10

    return {
        "symbol": symbol,
        "bars": rates,
        "spread_pips": round(spread_pips, 1),
        "bid": tick.bid,
        "ask": tick.ask,
        "balance": account.balance,
        "equity": account.equity,
        "open_positions": len(positions) if positions else 0,
        "positions_detail": positions if positions else [],
    }


def disconnect():
    mt5.shutdown()


if __name__ == "__main__":
    connect()
    snap = get_snapshot()
    print(
        f"Symbol: {snap['symbol']} | "
        f"Spread: {snap['spread_pips']} pips | "
        f"Bid/Ask: {snap['bid']}/{snap['ask']} | "
        f"Balance: {snap['balance']} | "
        f"Open trades: {snap['open_positions']}"
    )
    print(f"Last 3 bars:\n{snap['bars'][-3:]}")
    disconnect()