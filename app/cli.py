from __future__ import annotations

"""Единая CLI-точка входа для обслуживания проекта.

Через данный модуль запускаются загрузка данных, обучение моделей,
эксперименты по таргету, бэктестинг и единичный прогноз без Telegram-бота.
"""

import argparse
import json
from datetime import datetime, timedelta, timezone

from app.config import get_settings
from app.data.moex import ingest_candles, load_market_data
from app.ml.evaluation import backtest_ticker
from app.ml.experiments import best_target_experiment, run_target_experiments
from app.ml.inference import predict_ticker
from app.ml.profiles import get_model_profile
from app.ml.training import train_for_ticker


def _target_override_from_experiment(experiment: dict | None) -> dict | None:
    """Преобразует результат target-эксперимента в параметры переопределения профиля."""
    if not experiment:
        return None
    return {
        "target_mode": experiment["target_mode"],
        "target_horizon": int(experiment["target_horizon"]),
        "target_threshold": float(experiment["target_threshold"]),
        "target_volatility_multiplier": float(experiment["volatility_multiplier"]),
    }


def _resolve_date_window(
    settings,
    start: str | None,
    end: str | None,
    lookback_days: int | None = None,
) -> tuple[str, str]:
    """Нормализует входное окно дат, подставляя дефолтный lookback при пропусках."""
    now = datetime.now(timezone.utc)
    resolved_end = end or now.date().isoformat()
    resolved_start = start or (now - timedelta(days=lookback_days or settings.retrain_lookback_days)).date().isoformat()
    return resolved_start, resolved_end


def main() -> None:
    """Разбирает аргументы командной строки и маршрутизирует их в прикладные сценарии."""
    parser = argparse.ArgumentParser(description="MOEX IIS CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest")
    ingest_parser.add_argument("--ticker", required=True)
    ingest_parser.add_argument("--start", default=None)
    ingest_parser.add_argument("--end", default=None)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--ticker", required=True)
    train_parser.add_argument("--start", default=None)
    train_parser.add_argument("--end", default=None)
    train_parser.add_argument("--profile", default="balanced")
    train_parser.add_argument("--auto-target", action="store_true")
    train_parser.add_argument("--max-features", type=int, default=None)

    train_all_parser = subparsers.add_parser("train-all")
    train_all_parser.add_argument("--start", default=None)
    train_all_parser.add_argument("--end", default=None)
    train_all_parser.add_argument("--tickers", default=None, help="Comma-separated ticker list. Defaults to TRACKED_TICKERS.")
    train_all_parser.add_argument("--profiles", default="balanced", help="Comma-separated ML profiles, e.g. balanced,roc")
    train_all_parser.add_argument("--auto-target", action="store_true")
    train_all_parser.add_argument("--max-features", type=int, default=None)

    experiment_parser = subparsers.add_parser("experiment-targets")
    experiment_parser.add_argument("--ticker", required=True)
    experiment_parser.add_argument("--start", default=None)
    experiment_parser.add_argument("--end", default=None)
    experiment_parser.add_argument("--top", type=int, default=10)
    experiment_parser.add_argument("--profile", default=None)
    experiment_parser.add_argument("--sort-by", default=None)
    experiment_parser.add_argument("--max-features", type=int, default=None)

    backtest_parser = subparsers.add_parser("backtest")
    backtest_parser.add_argument("--ticker", required=True)
    backtest_parser.add_argument("--start", default=None)
    backtest_parser.add_argument("--end", default=None)
    backtest_parser.add_argument("--label", default=None)
    backtest_parser.add_argument("--profile", default="balanced")
    backtest_parser.add_argument("--plot", default=None)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--ticker", required=True)
    predict_parser.add_argument("--profile", default="balanced")

    args = parser.parse_args()
    settings = get_settings()

    if args.command == "ingest":
        start_date, end_date = _resolve_date_window(settings, args.start, args.end, settings.default_lookback_days)
        result = ingest_candles(args.ticker, start_date, end_date, settings.default_interval)
    elif args.command == "train":
        start_date, end_date = _resolve_date_window(settings, args.start, args.end)
        market_df = load_market_data(args.ticker, start_date, end_date, settings.default_interval, auto_fetch=True)
        target_override = None
        selected_experiment = None
        if args.auto_target:
            profile = get_model_profile(args.profile)
            selected_experiment = best_target_experiment(
                args.ticker,
                market_df,
                sort_by=profile.optimization_metric,
                profile_name=args.profile,
                max_features_override=args.max_features,
            )
            target_override = _target_override_from_experiment(selected_experiment)
        artifacts = train_for_ticker(
            args.ticker,
            market_df,
            profile_name=args.profile,
            target_override=target_override,
            max_features_override=args.max_features,
        )
        result = {
            "model_id": artifacts.manifest.model_id,
            "profile": artifacts.manifest.profile,
            "selected_target": target_override,
            "selected_experiment": selected_experiment,
            "metrics": artifacts.metrics,
            "backtest": artifacts.backtest,
        }
    elif args.command == "train-all":
        start_date, end_date = _resolve_date_window(settings, args.start, args.end)
        profiles = [item.strip().lower() for item in args.profiles.split(",") if item.strip()]
        tickers = (
            [item.strip().upper() for item in args.tickers.split(",") if item.strip()]
            if args.tickers
            else settings.tracked_tickers
        )
        result = {}
        for ticker in tickers:
            market_df = load_market_data(ticker, start_date, end_date, settings.default_interval, auto_fetch=True)
            result[ticker] = {}
            for profile in profiles:
                target_override = None
                selected_experiment = None
                if args.auto_target:
                    profile_spec = get_model_profile(profile)
                    selected_experiment = best_target_experiment(
                        ticker,
                        market_df,
                        sort_by=profile_spec.optimization_metric,
                        profile_name=profile,
                        max_features_override=args.max_features,
                    )
                    target_override = _target_override_from_experiment(selected_experiment)
                artifacts = train_for_ticker(
                    ticker,
                    market_df,
                    profile_name=profile,
                    target_override=target_override,
                    max_features_override=args.max_features,
                )
                result[ticker][profile] = {
                    "model_id": artifacts.manifest.model_id,
                    "profile": artifacts.manifest.profile,
                    "selected_target": target_override,
                    "selected_experiment": selected_experiment,
                    "metrics": artifacts.metrics,
                    "backtest": artifacts.backtest,
                }
    elif args.command == "experiment-targets":
        start_date, end_date = _resolve_date_window(settings, args.start, args.end)
        market_df = load_market_data(args.ticker, start_date, end_date, settings.default_interval, auto_fetch=True)
        result = run_target_experiments(
            args.ticker,
            market_df,
            sort_by=args.sort_by,
            profile_name=args.profile,
            max_features_override=args.max_features,
        )[: args.top]
    elif args.command == "backtest":
        start_date, end_date = _resolve_date_window(settings, args.start, args.end, settings.backtest_lookback_days)
        result = backtest_ticker(
            args.ticker,
            start_date,
            end_date,
            label=args.label,
            profile_name=args.profile,
            output_path=args.plot,
        )
    else:
        result = predict_ticker(args.ticker, profile_name=args.profile).__dict__

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
