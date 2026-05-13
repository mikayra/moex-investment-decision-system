from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from app.config import get_settings


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    description: str


FEATURE_RATIONALE: List[FeatureSpec] = [
    FeatureSpec("returns_lag_*", "Короткие лаги 1/2/3/5/10 отражают микроимпульс и реверсию на часовом горизонте."),
    FeatureSpec("sma_* / ema_*", "Периоды 5/10/20/50/100/200 покрывают внутринедельный, месячный и трендовый масштаб."),
    FeatureSpec("rsi_14, stoch, macd, cci_20", "Осцилляторы фиксируют перекупленность, импульс и расхождение тренда."),
    FeatureSpec("atr_14, bollinger", "ATR и полосы Боллинджера кодируют волатильность и положение цены в канале."),
    FeatureSpec("obv, volume_ratio, volume_change", "Объёмные признаки помогают отличать ложные движения от подтверждённых."),
    FeatureSpec("rolling_return_* / rolling_volatility_*", "Окна 6/12/24/48/120 часов описывают режим импульса и риска."),
    FeatureSpec("close_to_high_* / close_to_low_*", "Положение цены внутри локального диапазона помогает отличать пробой от отката."),
    FeatureSpec("candle_*", "Размер тела, тени и гэп открытия кодируют внутрисвечное давление покупателей и продавцов."),
    FeatureSpec("market_* / relative_* / beta_*", "Контекст индекса IMOEX помогает отделять общий рыночный фон от собственной силы акции."),
    FeatureSpec("peer_* / relative_peer_*", "Peer basket context captures whether the ticker moves with the rest of the tracked liquid names or shows relative strength."),
    FeatureSpec("usdrub_* / rtsi_* / relative_usdrub_* / relative_rtsi_*", "External FX and equity-index context helps the model see macro regime and relative strength."),
]


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    fast_line = _ema(close, fast)
    slow_line = _ema(close, slow)
    macd_line = fast_line - slow_line
    signal_line = _ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14, smooth: int = 3) -> tuple[pd.Series, pd.Series]:
    rolling_low = low.rolling(period).min()
    rolling_high = high.rolling(period).max()
    k = 100 * (close - rolling_low) / (rolling_high - rolling_low)
    d = k.rolling(smooth).mean()
    return k, d


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    typical_price = (high + low + close) / 3
    sma_tp = typical_price.rolling(period).mean()
    mad = typical_price.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (typical_price - sma_tp) / (0.015 * mad)


def _build_prefixed_context_features(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    context = df.copy().sort_values("time").reset_index(drop=True)
    context[f"{prefix}_returns"] = context["close"].pct_change()
    context[f"{prefix}_log_returns"] = np.log(context["close"] / context["close"].shift(1))
    context[f"{prefix}_rsi_14"] = _rsi(context["close"], 14)
    context_macd, context_macd_signal, context_macd_hist = _macd(context["close"])
    context[f"{prefix}_macd_pct"] = context_macd / context["close"]
    context[f"{prefix}_macd_signal_pct"] = context_macd_signal / context["close"]
    context[f"{prefix}_macd_hist_pct"] = context_macd_hist / context["close"]
    for period in (20, 50, 100):
        context[f"{prefix}_sma_{period}"] = _sma(context["close"], period)
        context[f"{prefix}_ema_{period}"] = _ema(context["close"], period)
        context[f"{prefix}_close_to_sma_{period}"] = context["close"] / context[f"{prefix}_sma_{period}"] - 1
        context[f"{prefix}_close_to_ema_{period}"] = context["close"] / context[f"{prefix}_ema_{period}"] - 1
        context[f"{prefix}_trend_sma_{period}"] = context[f"{prefix}_sma_{period}"] / context[f"{prefix}_sma_{period}"].shift(period) - 1
    for period in (6, 24, 48):
        context[f"{prefix}_rolling_return_{period}"] = context["close"] / context["close"].shift(period) - 1
        context[f"{prefix}_rolling_volatility_{period}"] = context[f"{prefix}_log_returns"].rolling(period).std()
        context[f"{prefix}_close_to_high_{period}"] = context["close"] / context["high"].rolling(period).max() - 1
        context[f"{prefix}_close_to_low_{period}"] = context["close"] / context["low"].rolling(period).min() - 1
    context[f"{prefix}_up_regime_24"] = (context[f"{prefix}_rolling_return_24"] > 0).astype(int)
    context[f"{prefix}_up_regime_48"] = (context[f"{prefix}_rolling_return_48"] > 0).astype(int)
    keep = ["time"] + [column for column in context.columns if column.startswith(f"{prefix}_")]
    return context[keep]


def _build_market_context_features(df: pd.DataFrame) -> pd.DataFrame:
    return _build_prefixed_context_features(df, "market")


def _build_peer_context_features(df: pd.DataFrame) -> pd.DataFrame:
    peers = df.copy().sort_values(["ticker", "time"]).reset_index(drop=True)
    if peers.empty:
        return pd.DataFrame(columns=["time"])

    peers["peer_returns"] = peers.groupby("ticker")["close"].pct_change()
    peers["peer_log_returns"] = peers.groupby("ticker")["close"].transform(lambda series: np.log(series / series.shift(1)))
    peers["peer_volume_change"] = peers.groupby("ticker")["volume"].pct_change()
    for period in (6, 24, 48):
        peers[f"peer_rolling_return_{period}"] = peers.groupby("ticker")["close"].transform(
            lambda series: series / series.shift(period) - 1
        )
        peers[f"peer_rolling_volatility_{period}"] = peers.groupby("ticker")["peer_log_returns"].transform(
            lambda series: series.rolling(period).std()
        )

    aggregated = (
        peers.groupby("time")
        .agg(
            peer_mean_return_1=("peer_returns", "mean"),
            peer_median_return_1=("peer_returns", "median"),
            peer_std_return_1=("peer_returns", "std"),
            peer_share_up_1=("peer_returns", lambda values: float((values > 0).mean())),
            peer_mean_volume_change=("peer_volume_change", "mean"),
            peer_share_positive_volume=("peer_volume_change", lambda values: float((values > 0).mean())),
            peer_mean_rolling_return_6=("peer_rolling_return_6", "mean"),
            peer_mean_rolling_return_24=("peer_rolling_return_24", "mean"),
            peer_mean_rolling_return_48=("peer_rolling_return_48", "mean"),
            peer_mean_rolling_volatility_6=("peer_rolling_volatility_6", "mean"),
            peer_mean_rolling_volatility_24=("peer_rolling_volatility_24", "mean"),
            peer_mean_rolling_volatility_48=("peer_rolling_volatility_48", "mean"),
        )
        .reset_index()
    )
    return aggregated


def build_features(
    df: pd.DataFrame,
    market_context_df: pd.DataFrame | None = None,
    peer_context_df: pd.DataFrame | None = None,
    extra_context_dfs: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    settings = get_settings()
    trend_periods = settings.feature_trend_periods
    regime_periods = settings.feature_regime_periods
    short_trend_period = 50 if 50 in trend_periods else trend_periods[max(0, len(trend_periods) - 2)]
    long_trend_period = trend_periods[-1]

    frame = df.copy().sort_values("time").reset_index(drop=True)
    frame["returns"] = frame["close"].pct_change()
    frame["log_returns"] = np.log(frame["close"] / frame["close"].shift(1))
    frame["high_low_spread"] = (frame["high"] - frame["low"]) / frame["close"]
    frame["close_open_spread"] = (frame["close"] - frame["open"]) / frame["open"]
    frame["open_gap"] = frame["open"] / frame["close"].shift(1) - 1

    candle_range = (frame["high"] - frame["low"]).replace(0, np.nan)
    candle_body = frame["close"] - frame["open"]
    frame["candle_body_pct"] = candle_body / frame["open"]
    frame["candle_body_to_range"] = candle_body / candle_range
    frame["upper_shadow_to_range"] = (frame["high"] - frame[["open", "close"]].max(axis=1)) / candle_range
    frame["lower_shadow_to_range"] = (frame[["open", "close"]].min(axis=1) - frame["low"]) / candle_range

    for period in trend_periods:
        frame[f"sma_{period}"] = _sma(frame["close"], period)
        frame[f"ema_{period}"] = _ema(frame["close"], period)
        frame[f"close_to_sma_{period}"] = frame["close"] / frame[f"sma_{period}"] - 1
        frame[f"close_to_ema_{period}"] = frame["close"] / frame[f"ema_{period}"] - 1
        frame[f"trend_sma_{period}"] = frame[f"sma_{period}"] / frame[f"sma_{period}"].shift(period) - 1
        frame[f"trend_ema_{period}"] = frame[f"ema_{period}"] / frame[f"ema_{period}"].shift(period) - 1

    frame["rsi_14"] = _rsi(frame["close"], 14)
    frame["rsi_delta_3"] = frame["rsi_14"] - frame["rsi_14"].shift(3)
    frame["rsi_delta_6"] = frame["rsi_14"] - frame["rsi_14"].shift(6)
    frame["macd"], frame["macd_signal"], frame["macd_hist"] = _macd(frame["close"])
    frame["macd_pct"] = frame["macd"] / frame["close"]
    frame["macd_signal_pct"] = frame["macd_signal"] / frame["close"]
    frame["macd_hist_pct"] = frame["macd_hist"] / frame["close"]
    frame["atr_14"] = _atr(frame["high"], frame["low"], frame["close"], 14)
    frame["atr_pct_14"] = frame["atr_14"] / frame["close"]
    frame["stoch_k"], frame["stoch_d"] = _stochastic(frame["high"], frame["low"], frame["close"])
    frame["stoch_diff"] = frame["stoch_k"] - frame["stoch_d"]
    frame["cci_20"] = _cci(frame["high"], frame["low"], frame["close"], 20)

    frame["bb_middle"] = frame["close"].rolling(20).mean()
    frame["bb_std"] = frame["close"].rolling(20).std()
    frame["bb_upper"] = frame["bb_middle"] + 2 * frame["bb_std"]
    frame["bb_lower"] = frame["bb_middle"] - 2 * frame["bb_std"]
    frame["bb_width"] = (frame["bb_upper"] - frame["bb_lower"]) / frame["bb_middle"]
    frame["bb_position"] = (frame["close"] - frame["bb_lower"]) / (frame["bb_upper"] - frame["bb_lower"])
    frame["bb_width_zscore_100"] = (
        (frame["bb_width"] - frame["bb_width"].rolling(100).mean()) / frame["bb_width"].rolling(100).std()
    )

    frame["volume_sma_10"] = frame["volume"].rolling(10).mean()
    frame["volume_ratio"] = frame["volume"] / frame["volume_sma_10"]
    frame["volume_change"] = frame["volume"].pct_change()
    frame["obv"] = (frame["volume"] * np.sign(frame["close"].diff()).fillna(0)).cumsum()
    frame["obv_change"] = frame["obv"].pct_change().replace([np.inf, -np.inf], np.nan)

    for period in regime_periods:
        rolling_return = frame["close"] / frame["close"].shift(period) - 1
        rolling_volatility = frame["log_returns"].rolling(period).std()
        rolling_high = frame["high"].rolling(period).max()
        rolling_low = frame["low"].rolling(period).min()
        volume_mean = frame["volume"].rolling(period).mean()
        volume_std = frame["volume"].rolling(period).std()

        frame[f"rolling_return_{period}"] = rolling_return
        frame[f"rolling_volatility_{period}"] = rolling_volatility
        frame[f"return_volatility_ratio_{period}"] = rolling_return / rolling_volatility.replace(0, np.nan)
        frame[f"close_to_high_{period}"] = frame["close"] / rolling_high - 1
        frame[f"close_to_low_{period}"] = frame["close"] / rolling_low - 1
        frame[f"drawdown_{period}"] = frame["close"] / rolling_high - 1
        frame[f"range_position_{period}"] = (frame["close"] - rolling_low) / (rolling_high - rolling_low)
        frame[f"volume_ratio_{period}"] = frame["volume"] / volume_mean
        frame[f"volume_zscore_{period}"] = (frame["volume"] - volume_mean) / volume_std.replace(0, np.nan)

    if 12 in regime_periods and 48 in regime_periods:
        frame["volatility_ratio_12_48"] = frame["rolling_volatility_12"] / frame["rolling_volatility_48"]
    if 24 in regime_periods and 120 in regime_periods:
        frame["volatility_ratio_24_120"] = frame["rolling_volatility_24"] / frame["rolling_volatility_120"]
    if 12 in regime_periods:
        frame["positive_return_share_12"] = (frame["returns"] > 0).rolling(12).mean()
    if 24 in regime_periods:
        frame["positive_return_share_24"] = (frame["returns"] > 0).rolling(24).mean()
    if short_trend_period in trend_periods and long_trend_period in trend_periods and short_trend_period != long_trend_period:
        frame[f"trend_regime_{short_trend_period}_{long_trend_period}"] = (
            frame[f"sma_{short_trend_period}"] > frame[f"sma_{long_trend_period}"]
        ).astype(int)
    if 20 in trend_periods:
        frame["price_above_sma_20"] = (frame["close"] > frame["sma_20"]).astype(int)
    if 50 in trend_periods:
        frame["price_above_sma_50"] = (frame["close"] > frame["sma_50"]).astype(int)

    for lag in (1, 2, 3, 5, 10):
        frame[f"returns_lag_{lag}"] = frame["returns"].shift(lag)
        frame[f"log_returns_lag_{lag}"] = frame["log_returns"].shift(lag)
        frame[f"close_lag_return_{lag}"] = frame["close"] / frame["close"].shift(lag) - 1
        frame[f"volume_change_lag_{lag}"] = frame["volume_change"].shift(lag)

    frame["hour"] = frame["time"].dt.hour
    frame["dayofweek"] = frame["time"].dt.dayofweek
    frame["month"] = frame["time"].dt.month
    frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"] / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"] / 24)
    frame["dayofweek_sin"] = np.sin(2 * np.pi * frame["dayofweek"] / 7)
    frame["dayofweek_cos"] = np.cos(2 * np.pi * frame["dayofweek"] / 7)

    if market_context_df is not None and not market_context_df.empty:
        market_context = _build_market_context_features(market_context_df)
        frame = pd.merge_asof(
            frame.sort_values("time"),
            market_context.sort_values("time"),
            on="time",
            direction="backward",
        )
        market_columns = [column for column in market_context.columns if column != "time"]
        frame[market_columns] = frame[market_columns].ffill()
        frame["relative_return_1"] = frame["returns"] - frame["market_returns"]
        frame["relative_log_return_1"] = frame["log_returns"] - frame["market_log_returns"]
        frame["relative_rsi_14"] = frame["rsi_14"] - frame["market_rsi_14"]
        frame["relative_macd_pct"] = frame["macd_pct"] - frame["market_macd_pct"]
        for period in (6, 24, 48):
            frame[f"relative_rolling_return_{period}"] = frame[f"rolling_return_{period}"] - frame[f"market_rolling_return_{period}"]
            frame[f"relative_volatility_{period}"] = (
                frame[f"rolling_volatility_{period}"] / frame[f"market_rolling_volatility_{period}"].replace(0, np.nan)
            )
            market_variance = frame["market_returns"].rolling(period).var().replace(0, np.nan)
            frame[f"beta_{period}"] = frame["returns"].rolling(period).cov(frame["market_returns"]) / market_variance
            frame[f"correlation_with_market_{period}"] = frame["returns"].rolling(period).corr(frame["market_returns"])
        frame["market_outperformance_24"] = frame["rolling_return_24"] - frame["market_rolling_return_24"]
        frame["market_outperformance_48"] = frame["rolling_return_48"] - frame["market_rolling_return_48"]
        frame["ticker_stronger_than_market"] = (frame["returns"] > frame["market_returns"]).astype(int)

    if extra_context_dfs:
        for alias, context_df in extra_context_dfs.items():
            if context_df is None or context_df.empty:
                continue
            prefix = alias.lower()
            context = _build_prefixed_context_features(context_df, prefix)
            frame = pd.merge_asof(
                frame.sort_values("time"),
                context.sort_values("time"),
                on="time",
                direction="backward",
            )
            context_columns = [column for column in context.columns if column != "time"]
            frame[context_columns] = frame[context_columns].ffill()
            frame[f"relative_{prefix}_return_1"] = frame["returns"] - frame[f"{prefix}_returns"]
            frame[f"relative_{prefix}_log_return_1"] = frame["log_returns"] - frame[f"{prefix}_log_returns"]
            frame[f"relative_{prefix}_rsi_14"] = frame["rsi_14"] - frame[f"{prefix}_rsi_14"]
            frame[f"relative_{prefix}_rolling_return_24"] = frame["rolling_return_24"] - frame[f"{prefix}_rolling_return_24"]
            frame[f"relative_{prefix}_rolling_return_48"] = frame["rolling_return_48"] - frame[f"{prefix}_rolling_return_48"]
            frame[f"relative_{prefix}_volatility_24"] = (
                frame["rolling_volatility_24"] / frame[f"{prefix}_rolling_volatility_24"].replace(0, np.nan)
            )
            frame[f"relative_{prefix}_volatility_48"] = (
                frame["rolling_volatility_48"] / frame[f"{prefix}_rolling_volatility_48"].replace(0, np.nan)
            )
            for period in (24, 48):
                context_variance = frame[f"{prefix}_returns"].rolling(period).var().replace(0, np.nan)
                frame[f"beta_to_{prefix}_{period}"] = frame["returns"].rolling(period).cov(frame[f"{prefix}_returns"]) / context_variance
                frame[f"correlation_with_{prefix}_{period}"] = frame["returns"].rolling(period).corr(frame[f"{prefix}_returns"])
            frame[f"outperformance_vs_{prefix}_24"] = frame["rolling_return_24"] - frame[f"{prefix}_rolling_return_24"]
            frame[f"outperformance_vs_{prefix}_48"] = frame["rolling_return_48"] - frame[f"{prefix}_rolling_return_48"]
            frame[f"ticker_stronger_than_{prefix}"] = (frame["returns"] > frame[f"{prefix}_returns"]).astype(int)

    if peer_context_df is not None and not peer_context_df.empty:
        peer_context = _build_peer_context_features(peer_context_df)
        frame = pd.merge_asof(
            frame.sort_values("time"),
            peer_context.sort_values("time"),
            on="time",
            direction="backward",
        )
        peer_columns = [column for column in peer_context.columns if column != "time"]
        frame[peer_columns] = frame[peer_columns].ffill()
        frame["relative_peer_return_1"] = frame["returns"] - frame["peer_mean_return_1"]
        frame["relative_peer_return_24"] = frame["rolling_return_24"] - frame["peer_mean_rolling_return_24"]
        frame["relative_peer_return_48"] = frame["rolling_return_48"] - frame["peer_mean_rolling_return_48"]
        frame["relative_peer_volume_change"] = frame["volume_change"] - frame["peer_mean_volume_change"]
        frame["relative_peer_volatility_24"] = (
            frame["rolling_volatility_24"] / frame["peer_mean_rolling_volatility_24"].replace(0, np.nan)
        )
        frame["relative_peer_volatility_48"] = (
            frame["rolling_volatility_48"] / frame["peer_mean_rolling_volatility_48"].replace(0, np.nan)
        )
        frame["peer_breadth_gap"] = frame["positive_return_share_24"] - frame["peer_share_up_1"]
        frame["ticker_stronger_than_peers"] = (frame["returns"] > frame["peer_mean_return_1"]).astype(int)
        frame["peer_dispersion_adjusted_return"] = frame["relative_peer_return_1"] / frame["peer_std_return_1"].replace(0, np.nan)

    return frame


def make_supervised_dataset(
    df: pd.DataFrame,
    target_horizon: int,
    target_threshold: float,
    target_mode: str = "fixed",
    target_volatility_multiplier: float = 0.35,
    market_context_df: pd.DataFrame | None = None,
    peer_context_df: pd.DataFrame | None = None,
    extra_context_dfs: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    frame = build_features(
        df,
        market_context_df=market_context_df,
        peer_context_df=peer_context_df,
        extra_context_dfs=extra_context_dfs,
    )
    frame["future_return"] = frame["close"].shift(-target_horizon) / frame["close"] - 1
    if target_mode in {"volatility_adjusted", "triple_barrier"}:
        horizon_volatility = frame["rolling_volatility_24"] * np.sqrt(max(target_horizon, 1))
        frame["target_threshold_used"] = np.maximum(
            target_threshold,
            horizon_volatility * target_volatility_multiplier,
        )
    elif target_mode == "direction":
        frame["target_threshold_used"] = 0.0
    else:
        frame["target_threshold_used"] = target_threshold
    if target_mode == "triple_barrier":
        frame["target"] = np.nan
        frame.loc[frame["future_return"] > frame["target_threshold_used"], "target"] = 1
        frame.loc[frame["future_return"] < -frame["target_threshold_used"], "target"] = 0
    else:
        frame["target"] = (frame["future_return"] > frame["target_threshold_used"]).astype(int)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.dropna().reset_index(drop=True)


def feature_columns(frame: pd.DataFrame) -> List[str]:
    settings = get_settings()
    excluded = {
        "time",
        "ticker",
        "interval",
        "target",
        "future_return",
        "target_threshold_used",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "atr_14",
        "bb_middle",
        "bb_upper",
        "bb_lower",
        "bb_std",
        "obv",
        "volume_sma_10",
        "macd",
        "macd_signal",
        "macd_hist",
    }
    excluded.update({f"sma_{period}" for period in settings.feature_trend_periods})
    excluded.update({f"ema_{period}" for period in settings.feature_trend_periods})
    excluded.update({f"market_sma_{period}" for period in (20, 50, 100)})
    excluded.update({f"market_ema_{period}" for period in (20, 50, 100)})
    for instrument in settings.additional_context_instruments:
        excluded.update({f"{instrument.alias}_sma_{period}" for period in (20, 50, 100)})
        excluded.update({f"{instrument.alias}_ema_{period}" for period in (20, 50, 100)})
    return [col for col in frame.columns if col not in excluded]
