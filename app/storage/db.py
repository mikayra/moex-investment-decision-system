from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from app.config import get_settings


@contextmanager
def db_connection():
    settings = get_settings()
    conn = psycopg2.connect(settings.database_dsn)
    try:
        yield conn
    finally:
        conn.close()


def ensure_schema() -> None:
    with db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS timescaledb;")
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS candles (
                    time TIMESTAMPTZ NOT NULL,
                    ticker VARCHAR(16) NOT NULL,
                    interval INTEGER NOT NULL,
                    open DOUBLE PRECISION,
                    high DOUBLE PRECISION,
                    low DOUBLE PRECISION,
                    close DOUBLE PRECISION,
                    volume DOUBLE PRECISION,
                    PRIMARY KEY (time, ticker, interval)
                );
                """
            )
            cursor.execute(
                """
                SELECT create_hypertable('candles', 'time', if_not_exists => TRUE);
                """
            )
        conn.commit()


def upsert_candles(rows: Iterable[tuple]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    with db_connection() as conn:
        with conn.cursor() as cursor:
            execute_values(
                cursor,
                """
                INSERT INTO candles (time, ticker, interval, open, high, low, close, volume)
                VALUES %s
                ON CONFLICT (time, ticker, interval) DO UPDATE
                SET open = EXCLUDED.open,
                    high = EXCLUDED.high,
                    low = EXCLUDED.low,
                    close = EXCLUDED.close,
                    volume = EXCLUDED.volume
                """,
                rows,
            )
        conn.commit()
    return len(rows)


def load_candles(ticker: str, start_date: str, end_date: str, interval: int) -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql(
            """
            SELECT time, ticker, interval, open, high, low, close, volume
            FROM candles
            WHERE ticker = %s AND interval = %s AND time BETWEEN %s AND %s
            ORDER BY time
            """,
            conn,
            params=[ticker.upper(), interval, start_date, end_date],
        )

