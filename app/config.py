from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class ContextInstrument:
    alias: str
    ticker: str
    board: str
    market: str
    engine: str


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "local"
    log_level: str = "INFO"

    db_name: str = Field(alias="DB_NAME")
    db_user: str = Field(alias="DB_USER")
    db_password: str = Field(alias="DB_PASSWORD")
    db_host: str = Field(alias="DB_HOST")
    db_port: int = Field(alias="DB_PORT")

    minio_endpoint: str = Field(alias="MINIO_ENDPOINT")
    minio_access_key: str = Field(alias="MINIO_ACCESS_KEY")
    minio_secret_key: str = Field(alias="MINIO_SECRET_KEY")
    minio_secure: bool = Field(default=False, alias="MINIO_SECURE")
    minio_bucket_raw: str = Field(default="raw-data", alias="MINIO_BUCKET_RAW")
    minio_bucket_models: str = Field(default="models", alias="MINIO_BUCKET_MODELS")

    telegram_bot_token: str = Field(default="", alias="TELEGRAM_BOT_TOKEN")
    telegram_proxy_url: str = Field(default="", alias="TELEGRAM_PROXY_URL")

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_base_url: str = Field(default="http://api:8000", alias="API_BASE_URL")

    tracked_tickers_raw: str = Field(default="SBER,GAZP,LKOH,TATN,GMKN", alias="TRACKED_TICKERS")
    reference_market_ticker: str = Field(default="IMOEX", alias="REFERENCE_MARKET_TICKER")
    reference_market_board: str = Field(default="SNDX", alias="REFERENCE_MARKET_BOARD")
    reference_market_market: str = Field(default="index", alias="REFERENCE_MARKET_MARKET")
    reference_market_engine: str = Field(default="stock", alias="REFERENCE_MARKET_ENGINE")
    additional_context_instruments_raw: str = Field(
        default="usdrub:USD000UTSTOM:CETS:selt:currency,rtsi:RTSI:SNDX:index:stock",
        alias="ADDITIONAL_CONTEXT_INSTRUMENTS",
    )
    default_interval: int = Field(default=60, alias="DEFAULT_INTERVAL")
    default_lookback_days: int = Field(default=90, alias="DEFAULT_LOOKBACK_DAYS")
    retrain_lookback_days: int = Field(default=365 * 5, alias="RETRAIN_LOOKBACK_DAYS")
    backtest_lookback_days: int = Field(default=365 * 5, alias="BACKTEST_LOOKBACK_DAYS")
    bot_backtest_lookback_days: int = Field(default=365, alias="BOT_BACKTEST_LOOKBACK_DAYS")
    feature_trend_periods_raw: str = Field(default="5,10,20,50,100,200", alias="FEATURE_TREND_PERIODS")
    feature_regime_periods_raw: str = Field(default="6,12,24,48,120", alias="FEATURE_REGIME_PERIODS")
    target_horizon: int = Field(default=4, alias="TARGET_HORIZON")
    target_threshold: float = Field(default=0.006, alias="TARGET_THRESHOLD")
    target_mode: str = Field(default="fixed", alias="TARGET_MODE")
    target_volatility_multiplier: float = Field(default=0.35, alias="TARGET_VOLATILITY_MULTIPLIER")
    test_size: float = Field(default=0.2, alias="TEST_SIZE")
    val_size: float = Field(default=0.2, alias="VAL_SIZE")
    prefect_timezone: str = Field(default="Europe/Moscow", alias="PREFECT_TIMEZONE")
    prefect_update_cron: str = Field(default="0 19 * * 1-5", alias="PREFECT_UPDATE_CRON")
    prefect_retrain_cron: str = Field(default="0 10 * * 6", alias="PREFECT_RETRAIN_CRON")
    prefect_runner_limit: int = Field(default=1, alias="PREFECT_RUNNER_LIMIT")
    prefect_pause_on_shutdown: bool = Field(default=False, alias="PREFECT_PAUSE_ON_SHUTDOWN")
    n_trials_optuna: int = Field(default=20, alias="N_TRIALS_OPTUNA")
    pca_variance_ratio: float = Field(default=0.95, alias="PCA_VARIANCE_RATIO")
    max_selected_features: int = Field(default=70, alias="MAX_SELECTED_FEATURES")
    feature_correlation_threshold: float = Field(default=0.96, alias="FEATURE_CORRELATION_THRESHOLD")
    enable_extra_trees: bool = Field(default=True, alias="ENABLE_EXTRA_TREES")
    retrain_sharpe_delta: float = Field(default=0.1, alias="RETRAIN_SHARPE_DELTA")
    promotion_min_roc_auc: float = Field(default=0.7, alias="PROMOTION_MIN_ROC_AUC")
    promotion_roc_auc_delta: float = Field(default=0.02, alias="PROMOTION_ROC_AUC_DELTA")
    promotion_min_f1: float = Field(default=0.55, alias="PROMOTION_MIN_F1")
    promotion_f1_delta: float = Field(default=0.05, alias="PROMOTION_F1_DELTA")
    balanced_promotion_f1_delta: float = Field(default=0.01, alias="BALANCED_PROMOTION_F1_DELTA")
    balanced_promotion_macro_f1_delta: float = Field(default=0.01, alias="BALANCED_PROMOTION_MACRO_F1_DELTA")
    balanced_promotion_max_sharpe_drop: float = Field(default=0.2, alias="BALANCED_PROMOTION_MAX_SHARPE_DROP")
    balanced_promotion_max_roc_auc_drop: float = Field(default=0.03, alias="BALANCED_PROMOTION_MAX_ROC_AUC_DROP")
    model_label_active: str = Field(default="active", alias="MODEL_LABEL_ACTIVE")
    model_label_candidate: str = Field(default="candidate", alias="MODEL_LABEL_CANDIDATE")

    @property
    def tracked_tickers(self) -> List[str]:
        return [item.strip().upper() for item in self.tracked_tickers_raw.split(",") if item.strip()]

    @property
    def additional_context_instruments(self) -> List[ContextInstrument]:
        instruments: list[ContextInstrument] = []
        raw_value = self.additional_context_instruments_raw.strip()
        if not raw_value:
            return instruments
        for chunk in raw_value.split(","):
            item = chunk.strip()
            if not item:
                continue
            parts = [part.strip() for part in item.split(":")]
            if len(parts) != 5:
                continue
            alias, ticker, board, market, engine = parts
            instruments.append(
                ContextInstrument(
                    alias=alias.lower(),
                    ticker=ticker.upper(),
                    board=board,
                    market=market,
                    engine=engine,
                )
            )
        return instruments

    @staticmethod
    def _parse_int_list(raw_value: str) -> List[int]:
        values: list[int] = []
        for item in raw_value.split(","):
            chunk = item.strip()
            if not chunk:
                continue
            try:
                parsed = int(chunk)
            except ValueError:
                continue
            if parsed > 0 and parsed not in values:
                values.append(parsed)
        return values

    @property
    def feature_trend_periods(self) -> List[int]:
        values = self._parse_int_list(self.feature_trend_periods_raw)
        return values or [5, 10, 20, 50, 100, 200]

    @property
    def feature_regime_periods(self) -> List[int]:
        values = self._parse_int_list(self.feature_regime_periods_raw)
        return values or [6, 12, 24, 48, 120]

    @property
    def database_dsn(self) -> str:
        return (
            f"dbname={self.db_name} user={self.db_user} password={self.db_password} "
            f"host={self.db_host} port={self.db_port}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
