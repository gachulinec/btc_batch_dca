"""
Batch DCA backtest with limit-order fill model.

Generalized from the original CRO bot — works for any OHLC asset, including BTC.

Key differences vs. legacy CRO version:
  * Reads OHLCV CSV (not just close). Triggers use HIGH/LOW to detect
    intra-candle limit-order fills, not the close-only proxy.
  * Limit-order semantics: TP and avg-down orders sit in the book at known
    levels and fill at the LIMIT price when high/low crosses them.
  * Base buy fills at the OPEN of the cooldown-expiry candle (no lookahead
    from the close that hasn't formed yet).
  * New batches are NOT eligible for TP/AD in the same candle they open
    (avoids same-candle round-trip).
  * Fee model is configurable. Default = maker fee 0.015 %.
  * avg_price on the first base buy now uses real CRO/BTC received
    (cost / net_qty) — fixes the legacy bug where TP fired below breakeven.
  * Hardcoded Docker data path removed — CSV path is a CLI argument.

CSV columns required: timestamp (ms), open, high, low, close, volume

Usage:
    uv run backtest.py data/BTC_1h.csv --preset btc_1h_winner --timeframe 1h
    uv run backtest.py data/BTC_1d.csv --preset btc_1d_winner --timeframe 1d
    uv run backtest.py data/BTC_1w.csv --preset btc_1w_winner --timeframe 1w
"""

import argparse
import csv
import datetime
from dataclasses import dataclass
from itertools import product as iterproduct
from typing import List, Optional


# ─── data loading ────────────────────────────────────────────────────────────

def load_candles(path: str) -> list:
    candles = []
    with open(path) as f:
        for row in csv.DictReader(f):
            candles.append({
                "ts":    int(row["timestamp"]),
                "open":  float(row["open"]),
                "high":  float(row["high"]),
                "low":   float(row["low"]),
                "close": float(row["close"]),
            })
    candles.sort(key=lambda c: c["ts"])
    return candles


# ─── data structures ─────────────────────────────────────────────────────────

@dataclass
class Batch:
    id: int
    quantity: float       # asset units actually held (post-fee, post-lot rounding)
    avg_price: float      # real cost basis = cost_usd / quantity
    cost_usd: float       # total USD spent (including fees in USD)
    open_ts: int
    open_idx: int         # index of the candle the batch was opened in
    close_ts: Optional[int] = None
    status: str = "OPEN"
    buy_count: int = 1
    sell_price: float = 0.0
    profit_usd: float = 0.0


# ─── core backtest ───────────────────────────────────────────────────────────

def run_backtest(candles: list, cfg: dict, track_equity: bool = False) -> dict:
    """
    cfg keys:
      initial_usd, batch_quantity, max_batch_quantity,
      avg_down_pct, take_profit_pct,
      base_buy_cooldown_min, fee_pct,
      [optional] max_open_batches, daily_base_buy_limit

    track_equity: when True, the result dict contains `equity_curve` — a
    list of (ts_ms, portfolio_value_usd) per candle close. Off by default
    so sweep performance stays unchanged.
    """
    usd = float(cfg["initial_usd"])
    fee_pct = cfg["fee_pct"] / 100.0
    # Optional taker/maker split (Binance/HL realistic fees). If absent,
    # both fall back to fee_pct so legacy cfgs keep their existing behaviour.
    taker_fee = cfg.get("taker_fee_pct", cfg["fee_pct"]) / 100.0
    maker_fee = cfg.get("maker_fee_pct", cfg["fee_pct"]) / 100.0
    batch_qty = float(cfg["batch_quantity"])
    max_qty = float(cfg["max_batch_quantity"])
    avg_down_pct = cfg["avg_down_pct"] / 100.0
    tp_pct = cfg["take_profit_pct"] / 100.0
    cooldown_ms = cfg["base_buy_cooldown_min"] * 60 * 1000
    max_open_batches = int(cfg.get("max_open_batches", 9_999_999))
    daily_buy_limit = int(cfg.get("daily_base_buy_limit", 9_999_999))

    batches: List[Batch] = []         # every batch ever opened (for final metrics)
    open_batches: List[Batch] = []    # currently-OPEN subset, insertion order
    batch_id_counter = 0
    last_base_buy_ts = -10**18
    current_day = -1
    daily_buy_count = 0
    _MS_PER_DAY = 86_400_000

    total_fees_usd = 0.0
    base_buys = 0
    avg_down_buys = 0
    tp_sells = 0

    peak_value = float(cfg["initial_usd"])
    max_drawdown = 0.0
    max_capital_utilized = 0.0
    equity_curve: list = [] if track_equity else None

    def portfolio_value(price: float) -> float:
        open_val = sum(b.quantity * price for b in open_batches)
        return usd + open_val

    def buy_at(fill_price: float, qty: float, fee: float):
        """USD-margin fee model: receive the
        exact qty ordered, pay fee in USD on top of the notional. The cost
        basis returned includes the buy fee so downstream TP triggers
        (avg_price × (1+tp)) realise true post-fee USD breakeven.

        Backward compatibility: when fee == 0 the result is identical to the
        legacy code path (exact qty, no rounding, no dust), so any existing
        cfg with `fee_pct = 0` behaves unchanged."""
        nonlocal usd, total_fees_usd
        gross_cost = qty * fill_price
        if fee <= 0:
            usd -= gross_cost
            return qty, gross_cost
        fee_usd = gross_cost * fee
        total_cost = gross_cost + fee_usd
        usd -= total_cost
        total_fees_usd += fee_usd
        return qty, total_cost

    # ─── main loop ───────────────────────────────────────────────────────────
    for i, candle in enumerate(candles):
        ts = candle["ts"]
        o, h, l, c = candle["open"], candle["high"], candle["low"], candle["close"]

        # Reset daily counter on UTC day rollover.
        day = ts // _MS_PER_DAY
        if day != current_day:
            current_day = day
            daily_buy_count = 0

        # ── 1. Base buy at OPEN (no lookahead). New batches are not eligible
        #       for TP/AD in this candle — that's checked via b.open_idx == i.
        #       max_open_batches caps concurrent positions; cooldown does NOT
        #       advance while we're at the cap, so a fresh slot opens
        #       immediately when something closes.
        #       daily_buy_limit caps base buys per UTC day.
        open_count = len(open_batches)
        if (open_count < max_open_batches
                and daily_buy_count < daily_buy_limit
                and (ts - last_base_buy_ts) >= cooldown_ms):
            gross_cost = batch_qty * o
            if usd >= gross_cost * (1 + taker_fee):
                # Base buy fills at OPEN (market-like) → taker
                net_qty, cost = buy_at(o, batch_qty, taker_fee)
                if net_qty > 0:
                    batch_id_counter += 1
                    new_batch = Batch(
                        id=batch_id_counter,
                        quantity=net_qty,
                        avg_price=cost / net_qty,   # real cost basis (fixes legacy N1 bug)
                        cost_usd=cost,
                        open_ts=ts,
                        open_idx=i,
                    )
                    batches.append(new_batch)
                    open_batches.append(new_batch)
                    last_base_buy_ts = ts
                    base_buys += 1
                    daily_buy_count += 1

        # ── 2. Take-profit limit fills (price reached avg*(1+tp) during candle)
        closed_this_candle = False
        for b in open_batches:
            if b.open_idx == i:
                continue  # new batch this candle — wait until next candle
            tp_limit = b.avg_price * (1 + tp_pct)
            if h >= tp_limit:
                fill_price = tp_limit
                revenue = b.quantity * fill_price
                # TP fills at known limit price → maker
                fee_usd = revenue * maker_fee
                net_revenue = revenue - fee_usd
                usd += net_revenue
                total_fees_usd += fee_usd
                b.profit_usd = net_revenue - b.cost_usd
                b.sell_price = fill_price
                b.close_ts = ts
                b.status = "CLOSED"
                tp_sells += 1
                closed_this_candle = True
        if closed_this_candle:
            open_batches = [b for b in open_batches if b.status == "OPEN"]

        # ── 3. Average-down limit fills (price reached avg*(1-ad) during candle)
        for b in open_batches:
            if b.open_idx == i:
                continue
            if b.quantity >= max_qty:
                continue
            ad_limit = b.avg_price * (1 - avg_down_pct)
            if l <= ad_limit:
                room = max_qty - b.quantity
                to_buy = min(batch_qty, room)
                gross_cost = to_buy * ad_limit
                if usd < gross_cost * (1 + maker_fee):
                    continue
                # AD fills at known limit price → maker
                net_qty, cost = buy_at(ad_limit, to_buy, maker_fee)
                if net_qty <= 0:
                    continue
                total_qty = b.quantity + net_qty
                total_cost = b.cost_usd + cost
                b.avg_price = total_cost / total_qty
                b.quantity = total_qty
                b.cost_usd = total_cost
                b.buy_count += 1
                avg_down_buys += 1

        # ── tracking
        pv = portfolio_value(c)
        if equity_curve is not None:
            equity_curve.append((ts, pv))
        if pv > peak_value:
            peak_value = pv
        dd = (peak_value - pv) / peak_value * 100
        if dd > max_drawdown:
            max_drawdown = dd
        deployed = cfg["initial_usd"] - usd
        if deployed > max_capital_utilized:
            max_capital_utilized = deployed

    # ─── final metrics ───────────────────────────────────────────────────────
    last_price = candles[-1]["close"]
    # Use first OPEN (price at the exact start of the window) so the B&H
    # benchmark is identical across timeframes for the same calendar window —
    # otherwise first_close differs by 1 candle width between 1h / 1D / 1W.
    first_price = candles[0]["open"]
    open_batches = [b for b in batches if b.status == "OPEN"]
    closed_batches = [b for b in batches if b.status == "CLOSED"]

    open_value = sum(b.quantity * last_price for b in open_batches)
    final_value = usd + open_value

    net_profit = final_value - cfg["initial_usd"]
    total_return_pct = net_profit / cfg["initial_usd"] * 100

    avg_hold_h = 0.0
    max_hold_h = 0.0
    last_ts = candles[-1]["ts"]
    if closed_batches:
        holds = [(b.close_ts - b.open_ts) / 3_600_000 for b in closed_batches]
        avg_hold_h = sum(holds) / len(holds)
        max_hold_h = max(holds)
    if open_batches:
        open_holds = [(last_ts - b.open_ts) / 3_600_000 for b in open_batches]
        max_hold_h = max(max_hold_h, max(open_holds))

    best_batch = max(closed_batches, key=lambda b: b.profit_usd, default=None)
    worst_batch = min(closed_batches, key=lambda b: b.profit_usd, default=None)
    max_buys_in_batch = max((b.buy_count for b in batches), default=0)

    closed_trades = [
        {
            "open_ts": b.open_ts,
            "close_ts": b.close_ts,
            "profit_usd": b.profit_usd,
            "cost_usd": b.cost_usd,
            "quantity": b.quantity,
            "avg_price": b.avg_price,
            "sell_price": b.sell_price,
            "buy_count": b.buy_count,
        }
        for b in closed_batches
    ]

    # Buy-and-hold benchmark, fees on BOTH entry and exit (USD-margin
    # model matching the strategy fee path). Net P&L equivalent to the spot
    # asset-based model up to 2nd-order terms in fee; the explicit USD model
    # keeps fee accounting consistent across the codebase.
    bnh_qty = cfg["initial_usd"] / (first_price * (1 + taker_fee))
    bnh_gross_exit = bnh_qty * last_price
    bnh_final = bnh_gross_exit * (1 - taker_fee)
    bnh_return_pct = (bnh_final - cfg["initial_usd"]) / cfg["initial_usd"] * 100

    return {
        "cfg": cfg,
        "final_value": final_value,
        "net_profit": net_profit,
        "total_return_pct": total_return_pct,
        "usd_balance": usd,
        "open_value": open_value,
        "base_buys": base_buys,
        "avg_down_buys": avg_down_buys,
        "tp_sells": tp_sells,
        "open_batches": len(open_batches),
        "closed_batches": len(closed_batches),
        "max_drawdown": max_drawdown,
        "avg_hold_h": avg_hold_h,
        "max_hold_h": max_hold_h,
        "max_capital_utilized": max_capital_utilized,
        "max_capital_pct": max_capital_utilized / cfg["initial_usd"] * 100,
        "best_profit": best_batch.profit_usd if best_batch else 0,
        "worst_profit": worst_batch.profit_usd if worst_batch else 0,
        "max_buys_in_batch": max_buys_in_batch,
        "total_fees_usd": total_fees_usd,
        "bnh_final": bnh_final,
        "bnh_return_pct": bnh_return_pct,
        "closed_trades": closed_trades,
        "last_price": last_price,
        "first_price": first_price,
        **({"equity_curve": equity_curve} if equity_curve is not None else {}),
    }


# ─── pretty printing ─────────────────────────────────────────────────────────

def print_result(r: dict, label: str = "") -> None:
    c = r["cfg"]
    print(f"""
{'='*70}
{label}
 CONFIG
   asset batch_quantity      : {c['batch_quantity']}
   max_batch_quantity        : {c['max_batch_quantity']}
   avg_down_pct              : {c['avg_down_pct']} %
   take_profit_pct           : {c['take_profit_pct']} %
   cooldown                  : {c['base_buy_cooldown_min']} min ({c['base_buy_cooldown_min']/60:.1f} h)
   fee_pct                   : {c['fee_pct']} %
   initial_usd               : {c['initial_usd']}

 RESULTS
   final value               : {r['final_value']:>12.2f} USD
   net profit                : {r['net_profit']:>+12.2f} USD
   total return              : {r['total_return_pct']:>+11.2f} %
   max drawdown              : {r['max_drawdown']:>11.2f} %
   max capital utilized      : {r['max_capital_utilized']:>11.2f} USD  ({r['max_capital_pct']:.1f} %)
   total fees paid           : {r['total_fees_usd']:>11.2f} USD

   base buys                 : {r['base_buys']}
   avg-down buys             : {r['avg_down_buys']}
   take-profit sells         : {r['tp_sells']}
   open batches at end       : {r['open_batches']}
   closed batches            : {r['closed_batches']}
   max buys in one batch     : {r['max_buys_in_batch']}
   avg hold time             : {r['avg_hold_h']:.1f} h
   max hold time             : {r['max_hold_h']:.1f} h ({r['max_hold_h']/24:.1f} d)
   best closed batch         : {r['best_profit']:>+11.2f} USD
   worst closed batch        : {r['worst_profit']:>+11.2f} USD

 BUY & HOLD (with fees both sides)
   first price               : {r['first_price']:.2f} USD
   last price                : {r['last_price']:.2f} USD
   B&H final                 : {r['bnh_final']:.2f} USD
   B&H return                : {r['bnh_return_pct']:>+11.2f} %
{'='*70}
""")


# ─── presets ─────────────────────────────────────────────────────────────────
# All presets run pure-strategy mode (fee_pct=0, no dust): only the strategy
# itself is tested, without exchange friction modelling.
#
# The three presets are the per-timeframe winners of the 164 640-combination
# grid sweep on the published window (2025-05-19 -> 2026-05-18), ranked by
# total return (paper Tables 4-6). Each was found on its own timeframe;
# build_cfg() only swaps the base-buy cooldown when a preset is run on
# another timeframe.

BTC_PRESETS = {
    # 1h winner: +13.24 % return, +40.47 pp alpha, 23.4 % max DD, 2 854 TPs
    "btc_1h_winner": {
        "initial_usd": 10000,
        "batch_quantity": 0.0005,
        "max_batch_quantity": 0.02,        # ratio R = 40
        "avg_down_pct": 3.0,
        "take_profit_pct": 0.5,
        "base_buy_cooldown_min": 60,
        "fee_pct": 0.0,
        "lot_size": 0.00001,
        "max_open_batches": 20,
    },
    # 1D winner: +11.26 % return, +38.49 pp alpha, 12.7 % max DD, 260 TPs
    "btc_1d_winner": {
        "initial_usd": 3000,
        "batch_quantity": 0.0002,
        "max_batch_quantity": 0.006,       # ratio R = 30
        "avg_down_pct": 10.0,
        "take_profit_pct": 3.0,
        "base_buy_cooldown_min": 1440,
        "fee_pct": 0.0,
        "lot_size": 0.00001,
        "max_open_batches": 20,
    },
    # 1W winner: +4.27 % return, +31.50 pp alpha, 10.7 % max DD, 14 TPs
    "btc_1w_winner": {
        "initial_usd": 1000,
        "batch_quantity": 0.002,
        "max_batch_quantity": 0.014,       # ratio R = 7
        "avg_down_pct": 15.0,
        "take_profit_pct": 1.0,
        "base_buy_cooldown_min": 10080,
        "fee_pct": 0.0,
        "lot_size": 0.00001,
        "max_open_batches": 1,
    },
}

# Base-buy cooldown = one candle of the timeframe (same as the grid sweep).
TIMEFRAME_COOLDOWN_MIN = {"1h": 60, "1d": 1440, "1w": 10080}


def build_cfg(preset_name: str, timeframe: str) -> dict:
    base = dict(BTC_PRESETS[preset_name])
    base["base_buy_cooldown_min"] = TIMEFRAME_COOLDOWN_MIN[timeframe]
    return base


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", help="Path to OHLCV CSV (timestamp,open,high,low,close,volume)")
    p.add_argument("--preset", choices=list(BTC_PRESETS.keys()), help="Predefined BTC config")
    p.add_argument("--timeframe", choices=["1h", "1d", "1w"], default="1h",
                   help="Adjusts cooldown to match candle size")
    args = p.parse_args()

    candles = load_candles(args.csv)
    print(f"Loaded {len(candles)} candles from {args.csv}")
    print(f"  range: {datetime.datetime.fromtimestamp(candles[0]['ts']//1000, tz=datetime.timezone.utc):%Y-%m-%d} "
          f"-> {datetime.datetime.fromtimestamp(candles[-1]['ts']//1000, tz=datetime.timezone.utc):%Y-%m-%d}")
    print(f"  first close: {candles[0]['close']:.2f}   last close: {candles[-1]['close']:.2f}")

    if args.preset:
        cfg = build_cfg(args.preset, args.timeframe)
        r = run_backtest(candles, cfg)
        print_result(r, label=f"  PRESET: {args.preset}  TIMEFRAME: {args.timeframe}")
    else:
        # Run all three presets for the given timeframe.
        for preset in BTC_PRESETS:
            cfg = build_cfg(preset, args.timeframe)
            r = run_backtest(candles, cfg)
            print_result(r, label=f"  PRESET: {preset}  TIMEFRAME: {args.timeframe}")


if __name__ == "__main__":
    main()
