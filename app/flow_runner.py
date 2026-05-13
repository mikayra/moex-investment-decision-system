from __future__ import annotations

import argparse

from prefect import serve
from prefect.schedules import Cron

from app.config import get_settings
from app.flows import retrain_flow, update_data_flow


def build_deployments():
    settings = get_settings()
    update_deployment = update_data_flow.to_deployment(
        name="daily-market-update",
        description=(
            "Daily scheduled pipeline that loads fresh MOEX candles, stores raw JSON backups in MinIO, "
            "and updates structured OHLCV series in TimescaleDB."
        ),
        schedule=Cron(settings.prefect_update_cron, timezone=settings.prefect_timezone),
        tags=["data", "moex", "daily"],
    )
    retrain_deployment = retrain_flow.to_deployment(
        name="weekly-model-retrain",
        description=(
            "Weekly scheduled ML pipeline: refresh data, run target search, retrain balanced/roc profiles, "
            "backtest candidates, and promote improved models."
        ),
        schedule=Cron(settings.prefect_retrain_cron, timezone=settings.prefect_timezone),
        tags=["ml", "retrain", "weekly"],
    )
    return update_deployment, retrain_deployment


def serve_flows() -> None:
    settings = get_settings()
    update_deployment, retrain_deployment = build_deployments()
    serve(
        update_deployment,
        retrain_deployment,
        pause_on_shutdown=settings.prefect_pause_on_shutdown,
        limit=settings.prefect_runner_limit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefect orchestration runner for MOEX IIS")
    parser.add_argument(
        "command",
        nargs="?",
        default="serve",
        choices=("serve", "update", "retrain"),
        help="serve scheduled Prefect deployments or run one flow once",
    )
    args = parser.parse_args()

    if args.command == "update":
        update_data_flow()
        return
    if args.command == "retrain":
        retrain_flow()
        return
    serve_flows()


if __name__ == "__main__":
    main()
