from __future__ import annotations

import unittest

import pandas as pd

from app.ml.backtest import run_backtest


class BacktestTests(unittest.TestCase):
    def test_backtest_closes_profitable_trade(self) -> None:
        frame = pd.DataFrame(
            [
                {"time": pd.Timestamp("2026-05-01T10:00:00Z"), "ticker": "SBER", "close": 100.0, "proba": 0.90},
                {"time": pd.Timestamp("2026-05-01T11:00:00Z"), "ticker": "SBER", "close": 110.0, "proba": 0.10},
            ]
        )

        result = run_backtest(frame, buy_threshold=0.55, sell_threshold=0.45)

        self.assertEqual(result.ticker, "SBER")
        self.assertEqual(result.trades, 1)
        self.assertEqual(result.win_rate, 1.0)
        self.assertGreater(result.cumulative_return, 0.0)

    def test_backtest_without_signals_keeps_capital_flat(self) -> None:
        frame = pd.DataFrame(
            [
                {"time": pd.Timestamp("2026-05-01T10:00:00Z"), "ticker": "SBER", "close": 100.0, "proba": 0.50},
                {"time": pd.Timestamp("2026-05-01T11:00:00Z"), "ticker": "SBER", "close": 101.0, "proba": 0.50},
            ]
        )

        result = run_backtest(frame, buy_threshold=0.55, sell_threshold=0.45)

        self.assertEqual(result.trades, 0)
        self.assertEqual(result.win_rate, 0.0)
        self.assertAlmostEqual(result.cumulative_return, 0.0, places=8)

    def test_backtest_closes_open_position_at_period_end(self) -> None:
        frame = pd.DataFrame(
            [
                {"time": pd.Timestamp("2026-05-01T10:00:00Z"), "ticker": "SBER", "close": 100.0, "proba": 0.90},
                {"time": pd.Timestamp("2026-05-01T11:00:00Z"), "ticker": "SBER", "close": 104.0, "proba": 0.60},
            ]
        )

        result = run_backtest(frame, buy_threshold=0.55, sell_threshold=0.45)

        self.assertEqual(result.trades, 1)
        self.assertEqual(result.win_rate, 1.0)
        self.assertGreater(result.cumulative_return, 0.0)


if __name__ == "__main__":
    unittest.main()
