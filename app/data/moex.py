from __future__ import annotations

import io
import json
from datetime import datetime
from time import sleep

import apimoex
import pandas as pd
import requests

from app.config import get_settings
from app.storage.db import ensure_schema, load_candles, upsert_candles
from app.storage.minio_client import get_minio_client


def _normalize_fetch_date(value: str) -> str:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat() if "T" in value else value


def _instrument_params(ticker: str) -> dict[str, str]:
    settings = get_settings()
    if ticker.upper() == settings.reference_market_ticker.upper():
        return {
            "board": settings.reference_market_board,
            "market": settings.reference_market_market,
            "engine": settings.reference_market_engine,
        }
    for instrument in settings.additional_context_instruments:
        if ticker.upper() == instrument.ticker.upper():
            return {
                "board": instrument.board,
                "market": instrument.market,
                "engine": instrument.engine,
            }
    return {"board": "TQBR", "market": "shares", "engine": "stock"}


def fetch_moex_candles(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: int,
    board: str | None = None,
    market: str | None = None,
    engine: str | None = None,
) -> pd.DataFrame:
    params = _instrument_params(ticker)
    resolved_board = board or params["board"]
    resolved_market = market or params["market"]
    resolved_engine = engine or params["engine"]
    payload = None
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with requests.Session() as session:
                payload = apimoex.get_board_candles(
                    session,
                    security=ticker.upper(),
                    interval=interval,
                    start=_normalize_fetch_date(start_date),
                    end=_normalize_fetch_date(end_date),
                    board=resolved_board,
                    market=resolved_market,
                    engine=resolved_engine,
                    columns=("begin", "open", "high", "low", "close", "volume"),
                )
            break
        except requests.exceptions.RequestException as exc:
            last_error = exc
            if attempt == 3:
                raise
            sleep(attempt)
    if payload is None and last_error is not None:
        raise last_error

    if not payload:
        return pd.DataFrame(columns=["time", "ticker", "interval", "open", "high", "low", "close", "volume"])

    frame = pd.DataFrame(payload).rename(columns={"begin": "time"})
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame["ticker"] = ticker.upper()
    frame["interval"] = interval
    for column in ("open", "high", "low", "close", "volume"):
        if column not in frame.columns:
            frame[column] = 0.0
    frame["volume"] = frame["volume"].fillna(0.0)
    return frame[["time", "ticker", "interval", "open", "high", "low", "close", "volume"]].sort_values("time")


def backup_raw_candles(df: pd.DataFrame, ticker: str, start_date: str, end_date: str, interval: int) -> str:
    settings = get_settings()
    client = get_minio_client()
    object_name = f"raw/{ticker.upper()}/{interval}/{_normalize_fetch_date(start_date)}_{_normalize_fetch_date(end_date)}.json"
    payload = df.to_dict(orient="records")
    raw = json.dumps(payload, ensure_ascii=False, default=str, indent=2).encode("utf-8")
    client.put_object(
        settings.minio_bucket_raw,
        object_name,
        data=io.BytesIO(raw),
        length=len(raw),
        content_type="application/json",
    )
    return object_name


def ingest_candles(ticker: str, start_date: str, end_date: str, interval: int) -> dict:
    ensure_schema()
    candles = fetch_moex_candles(ticker, start_date, end_date, interval)
    if candles.empty:
        return {"ticker": ticker.upper(), "inserted": 0, "backup_object": None}
    backup_object = backup_raw_candles(candles, ticker, start_date, end_date, interval)
    rows = list(candles.itertuples(index=False, name=None))
    inserted = upsert_candles(rows)
    return {"ticker": ticker.upper(), "inserted": inserted, "backup_object": backup_object}


def load_market_data(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: int,
    auto_fetch: bool = False,
    board: str | None = None,
    market: str | None = None,
    engine: str | None = None,
) -> pd.DataFrame:
    frame = load_candles(ticker, start_date, end_date, interval)
    should_fetch = frame.empty
    if not frame.empty:
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        requested_start = pd.to_datetime(start_date, utc=True)
        requested_end = pd.to_datetime(end_date, utc=True)
        should_fetch = frame["time"].min() > requested_start or frame["time"].max() < requested_end
    if auto_fetch and should_fetch:
        fetched = fetch_moex_candles(
            ticker,
            start_date,
            end_date,
            interval,
            board=board,
            market=market,
            engine=engine,
        )
        if not fetched.empty:
            ensure_schema()
            backup_raw_candles(fetched, ticker, start_date, end_date, interval)
            upsert_candles(list(fetched.itertuples(index=False, name=None)))
            frame = load_candles(ticker, start_date, end_date, interval)
    if not frame.empty:
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
    return frame


def load_reference_market_data(start_date: str, end_date: str, interval: int, auto_fetch: bool = True) -> pd.DataFrame:
    settings = get_settings()
    return load_market_data(
        settings.reference_market_ticker,
        start_date,
        end_date,
        interval,
        auto_fetch=auto_fetch,
    )


def load_peer_market_data(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: int,
    auto_fetch: bool = True,
) -> pd.DataFrame:
    settings = get_settings()
    peers = [item for item in settings.tracked_tickers if item.upper() != ticker.upper()]
    frames: list[pd.DataFrame] = []
    for peer in peers:
        frame = load_market_data(peer, start_date, end_date, interval, auto_fetch=auto_fetch)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["time", "ticker", "interval", "open", "high", "low", "close", "volume"])
    combined = pd.concat(frames, ignore_index=True)
    combined["time"] = pd.to_datetime(combined["time"], utc=True)
    return combined.sort_values(["time", "ticker"]).reset_index(drop=True)


def load_additional_context_data(
    start_date: str,
    end_date: str,
    interval: int,
    auto_fetch: bool = True,
) -> dict[str, pd.DataFrame]:
    settings = get_settings()
    contexts: dict[str, pd.DataFrame] = {}
    for instrument in settings.additional_context_instruments:
        frame = load_market_data(
            instrument.ticker,
            start_date,
            end_date,
            interval,
            auto_fetch=auto_fetch,
            board=instrument.board,
            market=instrument.market,
            engine=instrument.engine,
        )
        if not frame.empty:
            frame["time"] = pd.to_datetime(frame["time"], utc=True)
            contexts[instrument.alias] = frame.sort_values("time").reset_index(drop=True)
    return contexts
