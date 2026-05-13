from __future__ import annotations

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    ticker: str
    signal: str
    probability: float
    price: float
    explanation: list[str]
    model_info: dict


class StatusResponse(BaseModel):
    tickers: list[str]
    interval: int
    latest_models: dict


class MarketCandle(BaseModel):
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketSnapshotResponse(BaseModel):
    ticker: str
    latest_time: str
    period_start: str
    period_end: str
    interval: int
    price: float
    volume: float
    high: float
    low: float
    candles: list[MarketCandle]


class BacktestResponse(BaseModel):
    ticker: str
    model_id: str
    label: str
    profile: str
    period_start: str
    period_end: str
    window_mode: str
    window_days: int | None = None
    cumulative_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    trades: int


class ServiceInfoResponse(BaseModel):
    system_name: str
    user_interface: list[str]
    backend_services: list[str]
    storage_services: list[str]
    orchestration: list[str]
    external_systems: list[str]
    tracked_tickers: list[str]
    model_profiles: list[str]
    primary_endpoints: list[str]
