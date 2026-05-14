from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    ticker: str
    cumulative_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    trades: int
    equity_curve: list[dict]


def run_backtest(
    df: pd.DataFrame,
    buy_threshold: float = 0.55,
    sell_threshold: float = 0.45,
    initial_capital: float = 100_000.0,
    commission: float = 0.001,
) -> BacktestResult:
    capital = initial_capital
    position = 0.0
    entry_price = 0.0
    wins = 0
    trades = 0
    equity_curve: list[dict] = []

    for _, row in df.iterrows():
        signal = 0
        if row["proba"] >= buy_threshold:
            signal = 1
        elif row["proba"] <= sell_threshold:
            signal = -1

        if signal == 1 and position == 0:
            position = capital / (row["close"] * (1 + commission))
            capital -= position * row["close"] * (1 + commission)
            entry_price = row["close"]
        elif signal == -1 and position > 0:
            capital += position * row["close"] * (1 - commission)
            if row["close"] > entry_price:
                wins += 1
            trades += 1
            position = 0.0
            entry_price = 0.0

        equity_curve.append(
            {
                "time": row["time"].isoformat(),
                "equity": capital + position * row["close"],
                "price": row["close"],
                "proba": row["proba"],
            }
        )

    if position > 0 and not df.empty and equity_curve:
        last_close = float(df.iloc[-1]["close"])
        capital += position * last_close * (1 - commission)
        if last_close > entry_price:
            wins += 1
        trades += 1
        equity_curve[-1]["equity"] = capital

    equity = pd.DataFrame(equity_curve)
    returns = equity["equity"].pct_change().fillna(0)
    cumulative_return = equity["equity"].iloc[-1] / initial_capital - 1 if not equity.empty else 0.0
    sharpe = 0.0 if returns.std() == 0 else np.sqrt(252 * 24) * returns.mean() / returns.std()
    rolling_max = equity["equity"].cummax() if not equity.empty else pd.Series(dtype=float)
    drawdown = (equity["equity"] - rolling_max) / rolling_max if not equity.empty else pd.Series(dtype=float)
    max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0
    win_rate = wins / trades if trades else 0.0

    return BacktestResult(
        ticker=str(df["ticker"].iloc[0]) if "ticker" in df.columns and not df.empty else "UNKNOWN",
        cumulative_return=float(cumulative_return),
        sharpe_ratio=float(sharpe),
        max_drawdown=float(max_drawdown),
        win_rate=float(win_rate),
        trades=trades,
        equity_curve=equity_curve,
    )


def save_backtest_plot(result: BacktestResult, output_path: str) -> str:
    equity = pd.DataFrame(result.equity_curve)
    if equity.empty:
        raise ValueError("Equity curve is empty")

    equity["time"] = pd.to_datetime(equity["time"], utc=True)
    rolling_max = equity["equity"].cummax()
    drawdown = (equity["equity"] - rolling_max) / rolling_max

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(equity["time"], equity["equity"], color="navy", label="Equity")
    axes[0].set_title(f"Equity Curve: {result.ticker}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].fill_between(equity["time"], drawdown, 0, color="crimson", alpha=0.3, label="Drawdown")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
