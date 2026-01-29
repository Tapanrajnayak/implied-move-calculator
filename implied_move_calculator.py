#!/usr/bin/env python3
"""
Bulk Implied Move (1d) + Avg 1d Change calculator using yfinance.

What this script does:
- For a list of tickers, fetches spot price and nearest option expiration.
- Selects a liquid ATM strike (prefers highest volume/openInterest near-the-money).
- Computes ATM straddle mid (call_mid + put_mid) and:
    - implied_move_pct_to_expiry = 100 * (straddle / spot)
    - implied_move_pct_1d_approx = implied_move_pct_to_expiry / sqrt(days_to_expiry)
    - implied_move_dollars_1d_approx = spot * implied_move_pct_1d_approx / 100
- Computes Avg 1d Change over a lookback window (avg signed %, avg absolute %, std %).
- Returns a pandas DataFrame with results for all tickers and can save to CSV.

Requirements:
    pip install yfinance pandas numpy requests
Notes:
- This is an approximation. Scaling to 1-day uses sqrt(time) (common vol scaling).
- If a true 1-day expiry is available the scaling will be minimal; otherwise you get an approximate 1-day move.

Usage:
    python implied_move_bulk.py
    or import functions from this file and call bulk_implied_moves([...])
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import math
import time
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
import yfinance as yf


def get_spot_price(ticker_obj: yf.Ticker) -> float:
    """Try multiple ways to get a recent spot price."""
    # fast_info is the fastest when available
    try:
        fi = getattr(ticker_obj, "fast_info", None)
        if fi and "last_price" in fi and fi["last_price"] is not None:
            return float(fi["last_price"])
    except Exception:
        pass

    # fallback to history close
    try:
        hist = ticker_obj.history(period="3d", interval="1d", actions=False)
        if not hist.empty and "Close" in hist:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass

    # as last resort try info fields
    try:
        info = ticker_obj.info
        for key in ("previousClose", "regularMarketPrice"):
            if key in info and info[key] is not None:
                return float(info[key])
    except Exception:
        pass

    raise RuntimeError("Could not determine spot price")


def choose_expiration_nearby(ticker_obj: yf.Ticker, prefer_within_days: int = 7) -> Optional[str]:
    """Choose nearest expiration, preferring those within prefer_within_days days."""
    try:
        exps = list(ticker_obj.options)
    except Exception:
        exps = []

    if not exps:
        return None

    # Use timezone-aware UTC now to avoid deprecation warnings
    today = datetime.now(timezone.utc).date()
    exp_dates = []
    for e in exps:
        try:
            d = datetime.strptime(e, "%Y-%m-%d").date()
            exp_dates.append(d)
        except Exception:
            # skip unexpected formatting
            continue

    if not exp_dates:
        return None

    # prefer expirations that are >= today and within prefer_within_days
    valid_future = [d for d in exp_dates if d >= today]
    if valid_future:
        within = sorted(valid_future, key=lambda d: (d - today).days)
        for d in within:
            if 0 <= (d - today).days <= prefer_within_days:
                return d.strftime("%Y-%m-%d")
        return within[0].strftime("%Y-%m-%d")

    # otherwise return the closest (past) expiry (rare)
    closest = min(exp_dates, key=lambda d: abs((d - today).days))
    return closest.strftime("%Y-%m-%d")


def mid_price_from_row(row: pd.Series) -> Optional[float]:
    """Compute mid price from bid/ask or fall back to lastPrice."""
    try:
        bid = float(row.get("bid", np.nan)) if not pd.isna(row.get("bid", np.nan)) else np.nan
        ask = float(row.get("ask", np.nan)) if not pd.isna(row.get("ask", np.nan)) else np.nan
        last = float(row.get("lastPrice", np.nan)) if not pd.isna(row.get("lastPrice", np.nan)) else np.nan

        if not np.isnan(bid) and not np.isnan(ask) and bid > 0 and ask > 0:
            return float((bid + ask) / 2.0)
        if not np.isnan(last) and last > 0:
            return float(last)
    except Exception:
        pass
    return None


def select_liquid_atm_strike(calls: pd.DataFrame, puts: pd.DataFrame, spot: float,
                             max_strikes_nearby: int = 20) -> Optional[float]:
    """
    Pick a strike near-the-money with best liquidity.
    Strategy:
    - Combine strikes from both calls and puts.
    - Sort by distance to spot, take the nearest N strikes (max_strikes_nearby).
    - Choose the strike with highest (call.volume + put.volume) or (call.openInterest + put.openInterest).
    """
    if calls is None or puts is None or calls.empty or puts.empty:
        # If one side missing, try union of strikes
        strikes = sorted(set(calls["strike"].tolist() if calls is not None else []) |
                         set(puts["strike"].tolist() if puts is not None else []))
    else:
        strikes = sorted(set(calls["strike"].tolist()) | set(puts["strike"].tolist()))

    if not strikes:
        return None

    strikes_sorted = sorted(strikes, key=lambda s: abs(s - spot))
    nearby = strikes_sorted[:max_strikes_nearby]

    best_strike = None
    best_score = -1.0

    for s in nearby:
        # locate rows (may be missing on one side)
        call_row = calls[calls["strike"] == s]
        put_row = puts[puts["strike"] == s]

        call_vol = 0
        put_vol = 0
        call_oi = 0
        put_oi = 0

        if not call_row.empty:
            r = call_row.iloc[0]
            call_vol = int(r.get("volume") if not pd.isna(r.get("volume")) else 0)
            call_oi = int(r.get("openInterest") if not pd.isna(r.get("openInterest")) else 0)
        if not put_row.empty:
            r = put_row.iloc[0]
            put_vol = int(r.get("volume") if not pd.isna(r.get("volume")) else 0)
            put_oi = int(r.get("openInterest") if not pd.isna(r.get("openInterest")) else 0)

        vol_score = call_vol + put_vol
        oi_score = call_oi + put_oi
        # prefer volume first, then open interest, then closeness
        # Normalize by strike (avoid huge strikes dominating)
        score = vol_score * 1000 + oi_score - abs(s - spot)
        if score > best_score:
            best_score = score
            best_strike = s

    # If best_score is still very low (no liquidity), fallback to pure ATM
    if best_strike is None:
        best_strike = min(strikes, key=lambda s: abs(s - spot))
    return float(best_strike)


def implied_move_for_ticker(ticker_symbol: str, lookahead_max_days: int = 7,
                            prefer_liquidity_window: int = 20) -> Dict[str, Any]:
    """Compute implied move (1d approx) and avg 1d change for a single ticker."""
    out = {
        "ticker": ticker_symbol,
        "spot": None,
        "expiration_used": None,
        "days_to_expiry": None,
        "atm_strike": None,
        "call_mid": None,
        "put_mid": None,
        "straddle": None,
        "implied_move_pct_to_expiry": None,
        "implied_move_pct_1d_approx": None,
        "implied_move_dollars_1d_approx": None,
        "avg_signed_1d_pct": None,
        "avg_abs_1d_pct": None,
        "std_1d_pct": None,
        "sample_points": 0,
        "status": "ok",
        "error": None
    }

    try:
        t = yf.Ticker(ticker_symbol)
        spot = get_spot_price(t)
        out["spot"] = spot

        exp = choose_expiration_nearby(t, prefer_within_days=lookahead_max_days)
        if not exp:
            raise RuntimeError("No option expirations found")

        out["expiration_used"] = exp
        # attempt to fetch option chain
        opt = t.option_chain(exp)
        calls = opt.calls
        puts = opt.puts

        # select ATM liquid strike
        atm_strike = select_liquid_atm_strike(calls, puts, spot, max_strikes_nearby=prefer_liquidity_window)
        if atm_strike is None:
            raise RuntimeError("Could not determine ATM strike")

        out["atm_strike"] = atm_strike

        # get rows for strike (if multiple rows present we take first)
        call_row = calls[calls["strike"] == atm_strike]
        put_row = puts[puts["strike"] == atm_strike]
        if call_row.empty or put_row.empty:
            # if missing one side, try exact strike search with small tolerance (float issues)
            eps = 1e-6
            call_row = calls[np.isclose(calls["strike"], atm_strike, atol=eps)]
            put_row = puts[np.isclose(puts["strike"], atm_strike, atol=eps)]

        if call_row.empty or put_row.empty:
            raise RuntimeError("Missing call/put row for chosen strike")

        call_row = call_row.iloc[0]
        put_row = put_row.iloc[0]

        call_mid = mid_price_from_row(call_row)
        put_mid = mid_price_from_row(put_row)

        if call_mid is None or put_mid is None:
            # attempt to use lastPrice if mid unavailable
            if pd.notna(call_row.get("lastPrice")):
                call_mid = float(call_row.get("lastPrice"))
            if pd.notna(put_row.get("lastPrice")):
                put_mid = float(put_row.get("lastPrice"))

        if call_mid is None or put_mid is None:
            raise RuntimeError("Could not derive mids for ATM call/put")

        out["call_mid"] = call_mid
        out["put_mid"] = put_mid

        straddle = call_mid + put_mid
        out["straddle"] = straddle

        implied_move_pct_to_expiry = 100.0 * (straddle / spot)
        out["implied_move_pct_to_expiry"] = implied_move_pct_to_expiry

        # days to expiry (use timezone-aware now)
        exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
        days_to_expiry = max((exp_date - datetime.now(timezone.utc).date()).days, 1)
        out["days_to_expiry"] = days_to_expiry

        implied_move_pct_1d = implied_move_pct_to_expiry / math.sqrt(days_to_expiry)
        implied_move_dollars_1d = spot * implied_move_pct_1d / 100.0

        out["implied_move_pct_1d_approx"] = implied_move_pct_1d
        out["implied_move_dollars_1d_approx"] = implied_move_dollars_1d

        # compute avg 1d change
        # fetch a little more history than requested to ensure enough trading days
        lookback_days = 60
        hist = t.history(period=f"{int(lookback_days * 1.6)}d", interval="1d", actions=False)
        if hist is None or hist.empty or "Close" not in hist:
            raise RuntimeError("Could not fetch historical daily closes")

        closes = hist["Close"].dropna()
        daily_pct = closes.pct_change().dropna()
        if daily_pct.empty:
            raise RuntimeError("Not enough daily history to compute returns")

        out["avg_signed_1d_pct"] = float(daily_pct.mean() * 100.0)
        out["avg_abs_1d_pct"] = float(daily_pct.abs().mean() * 100.0)
        out["std_1d_pct"] = float(daily_pct.std() * 100.0)
        out["sample_points"] = int(daily_pct.shape[0])

    except Exception as e:
        out["status"] = "error"
        out["error"] = str(e)

    return out


def bulk_implied_moves(tickers: List[str], workers: int = 6, delay_between_requests: float = 0.1) -> pd.DataFrame:
    """
    Compute implied moves and avg 1d changes for many tickers in parallel.

    Parameters:
      - tickers: list of ticker symbols (strings)
      - workers: number of threads to use
      - delay_between_requests: small delay to avoid hammering the source; applied per-ticker start

    Returns:
      pandas.DataFrame with results.
    """
    results = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        future_to_ticker = {}
        for i, tk in enumerate(tickers):
            # small stagger to avoid bursting requests
            time.sleep(delay_between_requests)
            future = ex.submit(implied_move_for_ticker, tk)
            future_to_ticker[future] = tk

        for fut in as_completed(future_to_ticker):
            tk = future_to_ticker[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {
                    "ticker": tk,
                    "status": "error",
                    "error": f"Unhandled exception: {e}"
                }
            results.append(res)

    df = pd.DataFrame(results)
    # order columns in a friendly way
    columns_order = [
        "ticker", "status", "error", "spot",
        "expiration_used", "days_to_expiry", "atm_strike",
        "call_mid", "put_mid", "straddle",
        "implied_move_pct_to_expiry", "implied_move_pct_1d_approx", "implied_move_dollars_1d_approx",
        "avg_signed_1d_pct", "avg_abs_1d_pct", "std_1d_pct", "sample_points"
    ]
    cols = [c for c in columns_order if c in df.columns] + [c for c in df.columns if c not in columns_order]
    return df[cols]


if __name__ == "__main__":
    # Example run with defaults. Change tickers as needed.
    example_tickers = [
        "MSFT", 
        "GOOGL",
        "META",
        "NOW",
        "BA",
        "ADP"                  
        ]
    print(f"Running bulk implied move (1d approx) for: {', '.join(example_tickers)}")
    df = bulk_implied_moves(example_tickers, workers=4, delay_between_requests=0.2)
    pd.set_option("display.float_format", "{:,.4f}".format)
    print(df.to_string(index=False))

    # Optionally save CSV
    out_csv = "implied_moves_bulk_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved results to {out_csv}")