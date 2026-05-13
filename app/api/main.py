from __future__ import annotations

"""REST-слой системы прогнозирования и доступа к рыночным данным.

Модуль собирает пользовательские HTTP-запросы в единый фасад над
подсистемами прогнозирования, бэктестинга, загрузки рынка и реестром моделей.
"""

from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, HTTPException

from app.api.schemas import BacktestResponse, MarketSnapshotResponse, PredictionResponse, ServiceInfoResponse, StatusResponse
from app.config import get_settings
from app.data.moex import fetch_moex_candles, load_market_data
from app.logging_utils import configure_logging
from app.ml.evaluation import backtest_ticker
from app.ml.inference import predict_ticker
from app.ml.profiles import available_model_profiles
from app.ml.registry import ModelRegistry

settings = get_settings()
configure_logging(settings.log_level)
app = FastAPI(
    title="MOEX IIS API",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
)


def _default_backtest_dates() -> tuple[str, str]:
    """Возвращает стандартное окно дат для исторического бэктеста."""
    now = datetime.now(timezone.utc)
    end_date = now.date().isoformat()
    start_date = (now - timedelta(days=settings.backtest_lookback_days)).date().isoformat()
    return start_date, end_date


@app.get("/health")
def health() -> dict:
    """Служебная проверка доступности API и текущего окружения."""
    return {"status": "ok", "environment": settings.app_env}


@app.get("/info", response_model=ServiceInfoResponse)
def info():
    """Возвращает статическое описание системы и доступных публичных эндпоинтов."""
    return ServiceInfoResponse(
        system_name="MOEX IIS",
        user_interface=["Telegram Bot"],
        backend_services=["FastAPI Inference API", "Prefect Runner", "Prefect Server"],
        storage_services=["TimescaleDB", "MinIO"],
        orchestration=["update_data_flow", "retrain_flow"],
        external_systems=["MOEX ISS API", "Telegram"],
        tracked_tickers=settings.tracked_tickers,
        model_profiles=[profile.name for profile in available_model_profiles()],
        primary_endpoints=["/health", "/info", "/status", "/market/{ticker}", "/predict/{ticker}", "/backtest/{ticker}"],
    )


@app.get("/predict/{ticker}", response_model=PredictionResponse)
def predict(ticker: str, profile: str = "balanced"):
    """Строит прогноз по тикеру и возвращает торговый сигнал с объяснением."""
    try:
        result = predict_ticker(ticker, profile_name=profile)
        return PredictionResponse(**result.__dict__)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/status", response_model=StatusResponse)
def status():
    """Показывает последние active/candidate модели по каждому профилю и тикеру."""
    registry = ModelRegistry()
    latest = {}
    for ticker in settings.tracked_tickers:
        latest[ticker] = {}
        for profile in available_model_profiles():
            active = registry.get_latest(
                ticker,
                settings.model_label_active,
                profile=profile.name,
                allow_legacy=profile.name == "balanced",
            )
            candidate = registry.get_latest(
                ticker,
                settings.model_label_candidate,
                profile=profile.name,
                allow_legacy=profile.name == "balanced",
            )
            latest[ticker][profile.name] = {
                "active": active.__dict__ if active else None,
                "candidate": candidate.__dict__ if candidate else None,
            }
    return StatusResponse(tickers=settings.tracked_tickers, interval=settings.default_interval, latest_models=latest)


@app.get("/market/{ticker}", response_model=MarketSnapshotResponse)
def market(ticker: str, days: int = 30):
    """Отдаёт актуальный рыночный срез и последние свечи по инструменту."""
    try:
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=days)
        frame = load_market_data(ticker, start_date.isoformat(), end_date.isoformat(), settings.default_interval)
        if frame.empty:
            frame = fetch_moex_candles(
                ticker,
                start_date.date().isoformat(),
                end_date.date().isoformat(),
                settings.default_interval,
            )
        if frame.empty:
            raise ValueError(f"Нет рыночных данных для {ticker}")
        frame = frame.sort_values("time").tail(120)
        latest = frame.iloc[-1]
        candles = [
            {
                "time": row["time"].isoformat(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }
            for _, row in frame.iterrows()
        ]
        return MarketSnapshotResponse(
            ticker=ticker.upper(),
            latest_time=latest["time"].isoformat(),
            period_start=frame.iloc[0]["time"].isoformat(),
            period_end=frame.iloc[-1]["time"].isoformat(),
            interval=settings.default_interval,
            price=float(latest["close"]),
            volume=float(latest["volume"]),
            high=float(latest["high"]),
            low=float(latest["low"]),
            candles=candles,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/backtest/{ticker}", response_model=BacktestResponse)
def backtest(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    label: str | None = None,
    profile: str = "balanced",
    days: int | None = None,
):
    """Запускает бэктест выбранной модели на заданном или стандартном окне дат."""
    try:
        resolved_start, resolved_end = _default_backtest_dates()
        window_mode = "default"
        window_days = None
        if days is not None and start is None and end is None:
            resolved_end = datetime.now(timezone.utc).date().isoformat()
            resolved_start = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
            window_mode = "demo"
            window_days = days
        elif start is not None or end is not None:
            window_mode = "custom"
        result = backtest_ticker(
            ticker,
            start or resolved_start,
            end or resolved_end,
            label=label,
            profile_name=profile,
        )
        result["window_mode"] = window_mode
        result["window_days"] = window_days
        return BacktestResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
