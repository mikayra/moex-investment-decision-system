from __future__ import annotations

"""Онлайн-прогнозирование по активной или candidate-модели.

Модуль загружает артефакты модели из реестра, строит актуальный вектор
признаков по последним данным рынка и возвращает готовый торговый сигнал.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from app.config import get_settings
from app.data.moex import load_additional_context_data, load_market_data, load_peer_market_data, load_reference_market_data
from app.ml.features import build_features
from app.ml.profiles import get_model_profile
from app.ml.preprocessing import clean_market_data
from app.ml.registry import ModelRegistry


@dataclass
class PredictionResult:
    """Структурированный результат прогноза для API и Telegram-бота."""
    ticker: str
    signal: str
    probability: float
    price: float
    explanation: list[str]
    model_info: dict


def _resolve_decision_model(bundle: dict) -> tuple[Any, str]:
    """Извлекает из bundle фактическую модель, принимающую финальное решение."""
    metadata = bundle.get("metadata", {})
    model_name = str(metadata.get("decision_model_name") or "stacking")
    stacking_model = bundle["stacking_model"]
    if model_name == "stacking":
        return stacking_model, model_name
    return stacking_model.named_estimators_.get(model_name, stacking_model), model_name


def _latest_feature_row(
    df: pd.DataFrame,
    required_columns: list[str],
    market_context_df: pd.DataFrame | None = None,
    peer_context_df: pd.DataFrame | None = None,
    extra_context_dfs: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Строит последнюю строку признаков в том же формате, что использовался при обучении."""
    frame = build_features(
        clean_market_data(df),
        market_context_df=clean_market_data(market_context_df) if market_context_df is not None and not market_context_df.empty else None,
        peer_context_df=clean_market_data(peer_context_df) if peer_context_df is not None and not peer_context_df.empty else None,
        extra_context_dfs={
            alias: clean_market_data(context_df)
            for alias, context_df in (extra_context_dfs or {}).items()
            if context_df is not None and not context_df.empty
        }
        or None,
    ).dropna().reset_index(drop=True)
    if frame.empty:
        raise ValueError("Недостаточно данных для построения признаков и прогноза.")
    for column in required_columns:
        if column not in frame.columns:
            frame[column] = 0.0
    return frame.iloc[[-1]][required_columns]


def _explain_prediction(bundle: dict, X: pd.DataFrame) -> list[str]:
    """Формирует краткое объяснение прогноза по SHAP-значениям tree-компонент."""
    explainers = bundle["explainers"]
    feature_cols = explainers["feature_columns"]

    cat_values = explainers["catboost"].shap_values(X)[0]
    lgbm_values = explainers["lightgbm"].shap_values(X)[0]
    combined = np.abs(np.asarray(cat_values) + np.asarray(lgbm_values)) / 2

    ranked = sorted(zip(feature_cols, combined), key=lambda item: float(item[1]), reverse=True)[:3]
    return [f"{name}: вклад {float(value):.4f}" for name, value in ranked]


def predict_ticker(ticker: str, profile_name: str = "balanced") -> PredictionResult:
    """Возвращает инвестиционный сигнал по тикеру на основе последней доступной модели."""
    settings = get_settings()
    profile = get_model_profile(profile_name)
    registry = ModelRegistry()
    manifest = registry.get_latest(
        ticker,
        settings.model_label_active,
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

    bundle = registry.load_bundle(manifest)
    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=settings.default_lookback_days)
    market_df = load_market_data(
        ticker,
        start_date.isoformat(),
        end_date.isoformat(),
        settings.default_interval,
        auto_fetch=True,
    )
    if market_df.empty:
        raise ValueError(f"Нет данных для {ticker}")

    market_context_df = load_reference_market_data(
        start_date.isoformat(),
        end_date.isoformat(),
        settings.default_interval,
        auto_fetch=True,
    )
    peer_context_df = load_peer_market_data(
        ticker,
        start_date.isoformat(),
        end_date.isoformat(),
        settings.default_interval,
        auto_fetch=True,
    )
    extra_context_dfs = load_additional_context_data(
        start_date.isoformat(),
        end_date.isoformat(),
        settings.default_interval,
        auto_fetch=True,
    )

    X = _latest_feature_row(
        market_df,
        manifest.feature_columns,
        market_context_df=market_context_df,
        peer_context_df=peer_context_df,
        extra_context_dfs=extra_context_dfs,
    )
    X_scaled = pd.DataFrame(
        bundle["feature_scaler"].transform(X),
        columns=manifest.feature_columns,
        index=X.index,
    )
    decision_model, decision_model_name = _resolve_decision_model(bundle)
    probability = float(decision_model.predict_proba(X_scaled)[0, 1])

    metadata = bundle.get("metadata", {})
    buy_threshold = float(metadata.get("decision_threshold", manifest.metrics.get("decision_threshold", 0.55)))
    sell_threshold = float(metadata.get("decision_sell_threshold", manifest.metrics.get("decision_sell_threshold", min(0.45, 1 - buy_threshold))))
    if probability >= buy_threshold:
        signal = "BUY"
    elif probability <= sell_threshold:
        signal = "SELL"
    else:
        signal = "HOLD"

    explanation = _explain_prediction(bundle, X_scaled)
    latest_price = float(market_df.sort_values("time").iloc[-1]["close"])
    return PredictionResult(
        ticker=ticker.upper(),
        signal=signal,
        probability=probability,
        price=latest_price,
        explanation=explanation,
        model_info={
            "model_id": manifest.model_id,
            "label": manifest.label,
            "profile": manifest.profile,
            "profile_description": profile.description,
            "target_summary": manifest.target_summary or profile.target_summary,
            "trained_at": manifest.trained_at,
            "decision_model_name": decision_model_name,
            "metrics": manifest.metrics,
            "backtest": manifest.backtest,
        },
    )
