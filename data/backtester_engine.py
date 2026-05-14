"""
Vectorized backtest engine — AQRS-style approach.
Simulates trades on pipeline data with ATR-based SL/TP.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def backtest_symbol(pipeline_df: pd.DataFrame, symbol: str = "US30",
                    initial_balance: float = 10_000.0, risk_per_trade: float = 0.01,
                    rr_ratio: float = 1.0, stop_atr_mult: float = 2.5,
                    max_positions: int = 1, max_holding_bars: int | None = 48,
                    min_score: int = 60, allowed_signals: tuple = ("SMC_SETUP",),
                    allowed_sides: tuple = ("BUY", "SELL"), require_smc: bool = True,
                    max_daily_trades: int = 5,
                    max_daily_loss_pct: float = 4.0,
                    output_dir: str = "data/backtest") -> dict:
    """Vectorized backtest on pipeline data."""
    df = pipeline_df.sort_values("time").reset_index(drop=True).copy()

    # Convert time column to datetime if it's a string
    if df["time"].dtype == 'object':
        df["time"] = pd.to_datetime(df["time"])

    # Skip first 200 bars for ATR warm-up (14-period ATR needs time to stabilize)
    if len(df) < 250:
        logger.warning(f"Insufficient data for {symbol}: {len(df)} bars")
        return {"symbol": symbol, "error": "insufficient_data"}
    df = df.iloc[200:].reset_index(drop=True)

    df["atr_val"] = df.get("atr", pd.Series(0.001, index=df.index)).fillna(0.001)
    # Apply minimum ATR threshold to prevent unrealistic position sizes
    min_atr = 5.0  # Minimum 5 points ATR for US30
    df["atr_val"] = df["atr_val"].clip(lower=min_atr)
    df["stop_distance"] = df["atr_val"] * stop_atr_mult
    df["tp_distance"] = df["stop_distance"] * rr_ratio
    entry_mask = (
        df["signal"].isin(allowed_signals)
        & df["bias"].isin(allowed_sides)
    )
    if require_smc and "smc_score" in df:
        entry_mask &= df["smc_score"] >= min_score
    else:
        entry_mask &= df["score"] >= min_score
    buy_mask = entry_mask & (df["bias"] == "BUY")
    sell_mask = entry_mask & (df["bias"] == "SELL")

    trades = []
    balance = initial_balance
    peak_balance = initial_balance
    equity_curve = [initial_balance]
    daily_pnl = 0.0
    daily_trades = 0
    last_date = None
    open_positions = 0

    for i in range(len(df)):
        row = df.iloc[i]
        current_date = row["time"].date()

        if last_date is not None and current_date != last_date:
            daily_pnl = 0.0
            daily_trades = 0
        last_date = current_date

        # Always process exits before deciding whether a new entry is allowed.
        for t in trades:
            if t["exit_reason"] != "OPEN":
                continue
            h, l = row["high"], row["low"]
            if max_holding_bars is not None and i >= t["entry_bar"] + max_holding_bars:
                t["exit_time"] = row["time"]
                t["exit_price"] = row["close"]
                if t["side"] == "BUY":
                    t["pnl"] = (t["exit_price"] - t["entry_price"]) * t["position_size"]
                else:
                    t["pnl"] = (t["entry_price"] - t["exit_price"]) * t["position_size"]
                t["exit_reason"] = "TIME_EXIT"
                balance += t["pnl"]; daily_pnl += t["pnl"]; open_positions -= 1
                equity_curve.append(balance)
                continue
            if t["side"] == "BUY":
                if l <= t["stop_loss"]:
                    t["exit_time"] = row["time"]
                    t["exit_price"] = t["stop_loss"]
                    t["pnl"] = (t["exit_price"] - t["entry_price"]) * t["position_size"]
                    t["exit_reason"] = "SL"
                    balance += t["pnl"]; daily_pnl += t["pnl"]; open_positions -= 1
                    equity_curve.append(balance)
                elif h >= t["take_profit"]:
                    t["exit_time"] = row["time"]
                    t["exit_price"] = t["take_profit"]
                    t["pnl"] = (t["exit_price"] - t["entry_price"]) * t["position_size"]
                    t["exit_reason"] = "TP"
                    balance += t["pnl"]; daily_pnl += t["pnl"]; open_positions -= 1
                    equity_curve.append(balance)
            elif t["side"] == "SELL":
                if h >= t["stop_loss"]:
                    t["exit_time"] = row["time"]
                    t["exit_price"] = t["stop_loss"]
                    t["pnl"] = (t["entry_price"] - t["exit_price"]) * t["position_size"]
                    t["exit_reason"] = "SL"
                    balance += t["pnl"]; daily_pnl += t["pnl"]; open_positions -= 1
                    equity_curve.append(balance)
                elif l <= t["take_profit"]:
                    t["exit_time"] = row["time"]
                    t["exit_price"] = t["take_profit"]
                    t["pnl"] = (t["entry_price"] - t["exit_price"]) * t["position_size"]
                    t["exit_reason"] = "TP"
                    balance += t["pnl"]; daily_pnl += t["pnl"]; open_positions -= 1
                    equity_curve.append(balance)
        peak_balance = max(peak_balance, balance)

        daily_loss_limit = initial_balance * (max_daily_loss_pct / 100.0)
        if daily_pnl <= -daily_loss_limit:
            continue
        if daily_trades >= max_daily_trades:
            continue
        if open_positions >= max_positions:
            continue

        price = row["close"]

        if buy_mask.iloc[i]:
            sl = price - row["stop_distance"]
            tp = price + row["tp_distance"]
            pos_size = max(0.01, round((balance * risk_per_trade) / max(row["stop_distance"], 0.001), 2))
            trades.append({"symbol": symbol, "side": "BUY", "entry_time": row["time"],
                           "entry_price": price, "stop_loss": sl, "take_profit": tp,
                           "position_size": pos_size, "score": row.get("score", 0),
                           "smc_score": row.get("smc_score", 0),
                           "signal": row.get("signal", ""), "market_state": row.get("market_state", ""),
                           "setup_type": row.get("setup_type", ""),
                           "trend": row.get("trend", ""), "structure_bias": row.get("structure_bias", ""),
                           "h1_bias": row.get("h1_bias", ""),
                           "ob_retest": row.get("bull_ob_retest", 0),
                           "fvg_retest": row.get("bull_fvg_retest", 0),
                           "liquidity_sweep": row.get("bull_liquidity_sweep", 0),
                           "bos": row.get("bos_up", 0), "choch": row.get("choch_up", 0),
                           "trend_confirm": row.get("bull_trend_quality", 0),
                           "momentum_confirm": row.get("bull_momentum_confirm", 0),
                           "volume_confirm": row.get("bull_volume_confirm", 0),
                           "reversal_confirm": row.get("bull_reversal_confirm", 0),
                           "confirmation_count": row.get("bull_confirmation_count", 0),
                           "candle_confirm": row.get("bull_candle_confirm", 0),
                           "candle_score": row.get("bull_candle_score", 0),
                           "candle_pattern": row.get("bull_pattern_name", ""),
                           "trap_risk": row.get("bull_trap_risk", 0),
                           "entry_bar": i, "exit_time": pd.NaT,
                           "exit_price": 0.0, "pnl": 0.0, "exit_reason": "OPEN"})
            open_positions += 1
            daily_trades += 1
        elif sell_mask.iloc[i]:
            sl = price + row["stop_distance"]
            tp = price - row["tp_distance"]
            pos_size = max(0.01, round((balance * risk_per_trade) / max(row["stop_distance"], 0.001), 2))
            trades.append({"symbol": symbol, "side": "SELL", "entry_time": row["time"],
                           "entry_price": price, "stop_loss": sl, "take_profit": tp,
                           "position_size": pos_size, "score": row.get("score", 0),
                           "smc_score": row.get("smc_score", 0),
                           "signal": row.get("signal", ""), "market_state": row.get("market_state", ""),
                           "setup_type": row.get("setup_type", ""),
                           "trend": row.get("trend", ""), "structure_bias": row.get("structure_bias", ""),
                           "h1_bias": row.get("h1_bias", ""),
                           "ob_retest": row.get("bear_ob_retest", 0),
                           "fvg_retest": row.get("bear_fvg_retest", 0),
                           "liquidity_sweep": row.get("bear_liquidity_sweep", 0),
                           "bos": row.get("bos_down", 0), "choch": row.get("choch_down", 0),
                           "trend_confirm": row.get("bear_trend_quality", 0),
                           "momentum_confirm": row.get("bear_momentum_confirm", 0),
                           "volume_confirm": row.get("bear_volume_confirm", 0),
                           "reversal_confirm": row.get("bear_reversal_confirm", 0),
                           "confirmation_count": row.get("bear_confirmation_count", 0),
                           "candle_confirm": row.get("bear_candle_confirm", 0),
                           "candle_score": row.get("bear_candle_score", 0),
                           "candle_pattern": row.get("bear_pattern_name", ""),
                           "trap_risk": row.get("bear_trap_risk", 0),
                           "entry_bar": i, "exit_time": pd.NaT,
                           "exit_price": 0.0, "pnl": 0.0, "exit_reason": "OPEN"})
            open_positions += 1
            daily_trades += 1

    for t in trades:
        if t["exit_reason"] == "OPEN":
            t["exit_time"] = df.iloc[-1]["time"]
            t["exit_price"] = df.iloc[-1]["close"]
            if t["side"] == "BUY":
                t["pnl"] = (t["exit_price"] - t["entry_price"]) * t["position_size"]
            else:
                t["pnl"] = (t["entry_price"] - t["exit_price"]) * t["position_size"]
            t["exit_reason"] = "FORCE_CLOSE"
            balance += t["pnl"]
            equity_curve.append(balance)

    trades_df = pd.DataFrame(trades)
    closed = trades_df[trades_df["exit_reason"] != "OPEN"] if not trades_df.empty else trades_df
    winning = closed[closed["pnl"] > 0]
    losing = closed[closed["pnl"] < 0]
    breakeven = closed[closed["pnl"] == 0]
    total_pnl = trades_df["pnl"].sum() if not trades_df.empty else 0.0
    win_rate = len(winning) / len(closed) * 100 if len(closed) > 0 else 0
    profit_factor = (abs(winning["pnl"].sum() / losing["pnl"].sum())
                     if len(losing) > 0 and losing["pnl"].sum() != 0 else float('inf'))
    equity = pd.Series(equity_curve)
    drawdowns = (equity.cummax() - equity) / equity.cummax().replace(0, np.nan) * 100
    max_dd = drawdowns.max() if len(drawdowns) else 0
    total_return = ((balance - initial_balance) / initial_balance) * 100
    sharpe = (trades_df["pnl"].mean() / trades_df["pnl"].std() * np.sqrt(252)
              if not trades_df.empty and trades_df["pnl"].std() > 0 else 0)

    print(f"\n{'='*50}")
    print(f"BACKTEST RESULTS -- {symbol}")
    print(f"{'='*50}")
    print(f"Allowed Sides:    {', '.join(allowed_sides)}")
    print(f"Signals:          {', '.join(allowed_signals)}")
    print(f"Min Score:        {min_score}")
    print(f"Require SMC:      {require_smc}")
    print(f"Max Daily Trades: {max_daily_trades}")
    print(f"SL/TP:            {stop_atr_mult:.1f} ATR / {stop_atr_mult * rr_ratio:.1f} ATR")
    print(f"Max Hold Bars:    {max_holding_bars if max_holding_bars is not None else 'SL/TP only'}")
    print(f"Total Trades:     {len(trades)}")
    print(f"Winning:          {len(winning)}")
    print(f"Losing:           {len(losing)}")
    print(f"Breakeven:        {len(breakeven)}")
    print(f"Win Rate:         {win_rate:.1f}%")
    print(f"Profit Factor:    {profit_factor:.2f}")
    print(f"Total PnL:        ${total_pnl:+.2f}")
    print(f"Total Return:     {total_return:+.2f}%")
    print(f"Max Drawdown:     {max_dd:.2f}%")
    print(f"Sharpe Ratio:     {sharpe:.2f}")
    print(f"Final Balance:    ${balance:,.2f}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trades_df.to_csv(output_path / f"{symbol}_trades.csv", index=False)

    metrics = {"symbol": symbol, "initial_balance": initial_balance,
               "final_balance": round(balance, 2), "total_return_pct": round(total_return, 2),
               "allowed_sides": "+".join(allowed_sides),
               "allowed_signals": "+".join(allowed_signals),
               "min_score": min_score, "stop_atr_mult": stop_atr_mult,
               "rr_ratio": rr_ratio,
               "require_smc": require_smc,
               "max_daily_trades": max_daily_trades,
               "max_holding_bars": max_holding_bars if max_holding_bars is not None else "SL_TP_ONLY",
               "total_trades": len(trades), "winning_trades": len(winning),
               "losing_trades": len(losing), "breakeven_trades": len(breakeven),
               "win_rate_pct": round(win_rate, 1),
               "profit_factor": round(profit_factor, 2), "max_drawdown_pct": round(max_dd, 2),
               "sharpe_ratio": round(sharpe, 2), "total_pnl": round(total_pnl, 2)}
    pd.DataFrame([metrics]).to_csv(output_path / f"{symbol}_metrics.csv", index=False)
    return metrics


def run_full_backtest(symbols: list = None, data_dir: str = "data/pipeline",
                      initial_balance: float = 10_000.0, output_dir: str = "data/backtest"):
    """Run backtest on all symbols."""
    from features.pipeline_transforms import prepare_backtest_data
    pipeline_results = prepare_backtest_data(symbols, data_dir="data/clean")
    all_metrics = []
    for symbol, pipeline_df in pipeline_results.items():
        metrics = backtest_symbol(pipeline_df, symbol=symbol,
                                  initial_balance=initial_balance, output_dir=output_dir)
        all_metrics.append(metrics)
    total_pnl = sum(m["total_pnl"] for m in all_metrics)
    print(f"\nCOMBINED BACKTEST SUMMARY")
    print(f"Total PnL (both symbols): ${total_pnl:+.2f}")
    return all_metrics
