from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.config import get_settings
from app.data.moex import load_additional_context_data, load_market_data, load_peer_market_data, load_reference_market_data
from app.ml.backtest import run_backtest, save_backtest_plot
from app.ml.features import build_features
from app.ml.profiles import get_model_profile
from app.ml.preprocessing import clean_market_data
from app.ml.registry import ModelRegistry


def _resolve_decision_model(bundle: dict) -> tuple[Any, str]:
    metadata = bundle.get("metadata", {})
    model_name = str(metadata.get("decision_model_name") or "stacking")
    stacking_model = bundle["stacking_model"]
    if model_name == "stacking":
        return stacking_model, model_name
    return stacking_model.named_estimators_.get(model_name, stacking_model), model_name


def backtest_ticker(
    ticker: str,
    start_date: str,
    end_date: str,
    label: str | None = None,
    profile_name: str = "balanced",
    output_path: str | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    profile = get_model_profile(profile_name)
    registry = ModelRegistry()
    manifest = registry.get_latest(
        ticker,
        label or settings.model_label_active,
        profile=profile.name,
        allow_legacy=profile.name == "balanced",
    ) or registry.get_latest(
        ticker,
        settings.model_label_candidate,
        profile=profile.name,
        allow_legacy=profile.name == "balanced",
    )
    if manifest is None:
        raise FileNotFoundError(f"Для {ticker} не найдена активная или кандидатная модель профиля {profile.name}")

    market_df = load_market_data(ticker, start_date, end_date, settings.default_interval, auto_fetch=True)
    if market_df.empty:
        raise ValueError(f"Нет данных для {ticker} за период {start_date} - {end_date}")

    market_context_df = load_reference_market_data(start_date, end_date, settings.default_interval, auto_fetch=True)
    peer_context_df = load_peer_market_data(ticker, start_date, end_date, settings.default_interval, auto_fetch=True)
    extra_context_dfs = load_additional_context_data(start_date, end_date, settings.default_interval, auto_fetch=True)

    bundle = registry.load_bundle(manifest)
    features = build_features(
        clean_market_data(market_df),
        market_context_df=clean_market_data(market_context_df) if not market_context_df.empty else None,
        peer_context_df=clean_market_data(peer_context_df) if not peer_context_df.empty else None,
        extra_context_dfs={
            alias: clean_market_data(frame)
            for alias, frame in extra_context_dfs.items()
            if frame is not None and not frame.empty
        }
        or None,
    ).dropna().reset_index(drop=True)
    if features.empty:
        raise ValueError(f"Недостаточно данных для построения признаков и бэктеста по {ticker}.")
    for column in manifest.feature_columns:
        if column not in features.columns:
            features[column] = 0.0
    X = features[manifest.feature_columns]
    X_scaled = pd.DataFrame(
        bundle["feature_scaler"].transform(X),
        columns=manifest.feature_columns,
        index=X.index,
    )
    decision_model, decision_model_name = _resolve_decision_model(bundle)
    features["proba"] = decision_model.predict_proba(X_scaled)[:, 1]
    buy_threshold = float(bundle.get("metadata", {}).get("decision_threshold", manifest.metrics.get("decision_threshold", 0.55)))
    sell_threshold = float(bundle.get("metadata", {}).get("decision_sell_threshold", manifest.metrics.get("decision_sell_threshold", min(0.45, 1 - buy_threshold))))
    result = run_backtest(
        features[["time", "ticker", "close", "proba"]].copy(),
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
    )

    payload: dict[str, Any] = {
        "ticker": ticker.upper(),
        "model_id": manifest.model_id,
        "label": manifest.label,
        "profile": manifest.profile,
        "decision_model_name": decision_model_name,
        "period_start": start_date,
        "period_end": end_date,
        "cumulative_return": result.cumulative_return,
        "sharpe_ratio": result.sharpe_ratio,
        "max_drawdown": result.max_drawdown,
        "win_rate": result.win_rate,
        "trades": result.trades,
    }
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload["plot_path"] = save_backtest_plot(result, str(target))
    return payload
