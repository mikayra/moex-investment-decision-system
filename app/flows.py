from __future__ import annotations

"""Prefect-потоки для фонового обновления данных и переобучения моделей."""

from datetime import datetime, timedelta, timezone

from prefect import flow, get_run_logger, task

from app.config import get_settings
from app.data.moex import ingest_candles, load_market_data
from app.logging_utils import configure_logging
from app.ml.experiments import best_target_experiment
from app.ml.profiles import get_model_profile
from app.ml.training import train_for_ticker


settings = get_settings()
configure_logging(settings.log_level)


@task(
    name="update_ticker_task",
    retries=3,
    retry_delay_seconds=60,
)
def update_ticker_task(ticker: str) -> dict:
    """Загружает и сохраняет свежие рыночные данные по одному инструменту."""
    now = datetime.now(timezone.utc)
    start = (now - timedelta(days=settings.default_lookback_days)).date().isoformat()
    end = now.date().isoformat()
    return ingest_candles(ticker, start, end, settings.default_interval)


@task(
    name="retrain_ticker_task",
    retries=2,
    retry_delay_seconds=300,
    timeout_seconds=60 * 60 * 6,
)
def retrain_ticker_task(ticker: str) -> dict:
    """Переобучает все поддерживаемые ML-профили для одного тикера."""
    now = datetime.now(timezone.utc)
    start = (now - timedelta(days=settings.retrain_lookback_days)).date().isoformat()
    end = now.date().isoformat()
    market_df = load_market_data(ticker, start, end, settings.default_interval, auto_fetch=True)
    results = []
    for profile_name in ("balanced", "roc"):
        profile = get_model_profile(profile_name)
        selected_experiment = best_target_experiment(
            ticker,
            market_df,
            sort_by=profile.optimization_metric,
            profile_name=profile_name,
        )
        target_override = (
            {
                "target_mode": selected_experiment["target_mode"],
                "target_horizon": int(selected_experiment["target_horizon"]),
                "target_threshold": float(selected_experiment["target_threshold"]),
                "target_volatility_multiplier": float(selected_experiment["volatility_multiplier"]),
            }
            if selected_experiment
            else None
        )
        artifacts = train_for_ticker(
            ticker,
            market_df,
            profile_name=profile_name,
            target_override=target_override,
        )
        results.append(
            {
                "profile": profile_name,
                "model_id": artifacts.manifest.model_id,
                "selected_target": target_override,
                "metrics": artifacts.metrics,
                "backtest": artifacts.backtest,
            }
        )
    return {"ticker": ticker, "profiles": results}


@flow(
    name="update_data_flow",
    description="Daily MOEX market data ingestion with raw backup to MinIO and structured persistence in TimescaleDB.",
)
def update_data_flow() -> list[dict]:
    """Оркестрирует ежедневное обновление всех базовых и контекстных инструментов."""
    logger = get_run_logger()
    tickers_to_update = list(
        dict.fromkeys(
            [
                *settings.tracked_tickers,
                settings.reference_market_ticker,
                *[instrument.ticker for instrument in settings.additional_context_instruments],
            ]
        )
    )
    results = [update_ticker_task.submit(ticker).result() for ticker in tickers_to_update]
    logger.info("Updated data for %s", [item["ticker"] for item in results])
    return results


@flow(
    name="retrain_flow",
    description="Weekly model retraining, target search, backtesting, and candidate promotion for tracked MOEX tickers.",
)
def retrain_flow() -> list[dict]:
    """Запускает полный weekly-цикл: обновление данных, target-search и retrain."""
    logger = get_run_logger()
    update_data_flow()
    results = [retrain_ticker_task.submit(ticker).result() for ticker in settings.tracked_tickers]
    logger.info("Retrained models for %s", [item["ticker"] for item in results])
    return results


if __name__ == "__main__":
    retrain_flow()
