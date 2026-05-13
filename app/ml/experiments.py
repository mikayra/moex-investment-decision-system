from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from app.config import get_settings
from app.data.moex import load_additional_context_data, load_peer_market_data, load_reference_market_data
from app.ml.features import feature_columns, make_supervised_dataset
from app.ml.profiles import get_model_profile
from app.ml.preprocessing import clean_market_data
from app.ml.training import (
    _best_threshold,
    _classification_metric,
    _naive_metric_baseline,
    _select_feature_subset,
    _time_split,
)


@dataclass(frozen=True)
class TargetExperiment:
    target_mode: str
    target_horizon: int
    volatility_multiplier: float
    target_threshold: float


def _evaluate_experiment(
    ticker: str,
    market_df: pd.DataFrame,
    experiment: TargetExperiment,
    market_context_df: pd.DataFrame | None = None,
    peer_context_df: pd.DataFrame | None = None,
    extra_context_dfs: dict[str, pd.DataFrame] | None = None,
    optimization_metric: str = "f1",
    max_features_override: int | None = None,
) -> dict[str, Any] | None:
    settings = get_settings()
    supervised = make_supervised_dataset(
        market_df,
        target_horizon=experiment.target_horizon,
        target_threshold=experiment.target_threshold,
        target_mode=experiment.target_mode,
        target_volatility_multiplier=experiment.volatility_multiplier,
        market_context_df=market_context_df,
        peer_context_df=peer_context_df,
        extra_context_dfs=extra_context_dfs,
    )
    if len(supervised) < 800 or supervised["target"].nunique() < 2:
        return None

    all_features = feature_columns(supervised)
    train_df, val_df, test_df = _time_split(supervised)
    y_train, y_val, y_test = train_df["target"], val_df["target"], test_df["target"]
    if min(y_train.nunique(), y_val.nunique(), y_test.nunique()) < 2:
        return None

    features = _select_feature_subset(
        train_df,
        all_features,
        y_train,
        max_features_override if max_features_override is not None else settings.max_selected_features,
        settings.feature_correlation_threshold,
    )
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(train_df[features]), columns=features, index=train_df.index)
    X_val = pd.DataFrame(scaler.transform(val_df[features]), columns=features, index=val_df.index)
    X_test = pd.DataFrame(scaler.transform(test_df[features]), columns=features, index=test_df.index)

    model = LGBMClassifier(
        n_estimators=500,
        max_depth=4,
        num_leaves=24,
        learning_rate=0.035,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=42,
        verbosity=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(40), lgb.log_evaluation(0)])
    val_proba = model.predict_proba(X_val)[:, 1]
    threshold, validation_profile_score = _best_threshold(y_val, val_proba, optimization_metric)
    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= threshold).astype(int)
    f1_value = float(f1_score(y_test, test_pred, zero_division=0))
    macro_f1_value = float(f1_score(y_test, test_pred, average="macro", zero_division=0))
    naive_positive_f1 = float(f1_score(y_test, np.ones(len(y_test), dtype=int), zero_division=0))
    naive_macro_f1 = _naive_metric_baseline(y_test, "macro_f1")

    return {
        "ticker": ticker.upper(),
        "target_mode": experiment.target_mode,
        "target_horizon": experiment.target_horizon,
        "volatility_multiplier": experiment.volatility_multiplier,
        "target_threshold": experiment.target_threshold,
        "rows": int(len(supervised)),
        "features_all": int(len(all_features)),
        "features_selected": int(len(features)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_val": float(y_val.mean()),
        "positive_rate_test": float(y_test.mean()),
        "threshold_mean": float(supervised["target_threshold_used"].mean()),
        "validation_roc_auc": float(roc_auc_score(y_val, val_proba)),
        "roc_auc": float(roc_auc_score(y_test, test_proba)),
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "f1": f1_value,
        "macro_f1": macro_f1_value,
        "f1_lift": float(f1_value - naive_positive_f1),
        "macro_f1_lift": float(macro_f1_value - naive_macro_f1),
        "naive_positive_f1": naive_positive_f1,
        "naive_macro_f1": float(naive_macro_f1),
        "decision_threshold": float(threshold),
        "validation_profile_score": float(validation_profile_score),
        "validation_f1_at_threshold": float(f1_score(y_val, (val_proba >= threshold).astype(int), zero_division=0)),
        "validation_macro_f1_at_threshold": float(
            f1_score(y_val, (val_proba >= threshold).astype(int), average="macro", zero_division=0)
        ),
        "validation_metric_at_threshold": float(
            _classification_metric(y_val, (val_proba >= threshold).astype(int), optimization_metric)
        ),
    }


def _experiment_grid(profile_name: str | None = None) -> list[TargetExperiment]:
    profile_key = (profile_name or "").strip().lower()
    if profile_key == "balanced":
        grid = [
            TargetExperiment("direction", horizon, 0.0, 0.0)
            for horizon in (4, 6, 8, 12)
        ]
        grid.extend(
            TargetExperiment("fixed", horizon, 0.0, threshold)
            for horizon in (4, 6, 8, 12)
            for threshold in (0.0, 0.001, 0.002, 0.004)
        )
        grid.extend(
            TargetExperiment("volatility_adjusted", horizon, multiplier, threshold)
            for horizon in (4, 8, 12)
            for multiplier in (0.15, 0.25, 0.35)
            for threshold in (0.0, 0.001, 0.002)
        )
        grid.extend(
            TargetExperiment("triple_barrier", horizon, multiplier, threshold)
            for horizon in (6, 8, 12)
            for multiplier in (0.15, 0.25, 0.35)
            for threshold in (0.001, 0.002)
        )
        return grid

    if profile_key == "roc":
        grid = [
            TargetExperiment("fixed", horizon, 0.0, threshold)
            for horizon in (4, 8, 16, 24, 40)
            for threshold in (0.0, 0.002, 0.004, 0.006)
        ]
        grid.extend(
            TargetExperiment("volatility_adjusted", horizon, multiplier, threshold)
            for horizon in (4, 8, 16, 24)
            for multiplier in (0.15, 0.25, 0.35, 0.5)
            for threshold in (0.0, 0.002, 0.004)
        )
        return grid

    grid = [
        TargetExperiment("fixed", horizon, 0.0, threshold)
        for horizon in (4, 8, 16, 24, 40)
        for threshold in (0.0, 0.002, 0.004, 0.006)
    ]
    grid.extend(
        TargetExperiment("triple_barrier", horizon, multiplier, 0.002)
        for horizon in (8, 16, 24, 40)
        for multiplier in (0.25, 0.35, 0.5, 0.75, 1.0)
    )
    return grid


def run_target_experiments(
    ticker: str,
    market_df: pd.DataFrame,
    sort_by: str | None = None,
    profile_name: str | None = None,
    max_features_override: int | None = None,
) -> list[dict[str, Any]]:
    resolved_sort_by = (
        sort_by.lower()
        if sort_by
        else get_model_profile(profile_name).optimization_metric if profile_name
        else "roc_auc"
    )
    clean_market_df = clean_market_data(market_df)
    if clean_market_df.empty:
        return []
    market_context_df = load_reference_market_data(
        clean_market_df["time"].min().isoformat(),
        clean_market_df["time"].max().isoformat(),
        get_settings().default_interval,
        auto_fetch=True,
    )
    if not market_context_df.empty:
        market_context_df = clean_market_data(market_context_df)
    peer_context_df = load_peer_market_data(
        ticker,
        clean_market_df["time"].min().isoformat(),
        clean_market_df["time"].max().isoformat(),
        get_settings().default_interval,
        auto_fetch=True,
    )
    if not peer_context_df.empty:
        peer_context_df = clean_market_data(peer_context_df)
    extra_context_dfs = load_additional_context_data(
        clean_market_df["time"].min().isoformat(),
        clean_market_df["time"].max().isoformat(),
        get_settings().default_interval,
        auto_fetch=True,
    )
    extra_context_dfs = {
        alias: clean_market_data(frame)
        for alias, frame in extra_context_dfs.items()
        if frame is not None and not frame.empty
    }
    results = []
    optimization_metric = get_model_profile(profile_name).optimization_metric if profile_name else "roc_auc"
    for experiment in _experiment_grid(profile_name):
        result = _evaluate_experiment(
            ticker,
            clean_market_df,
            experiment,
            market_context_df=market_context_df if not market_context_df.empty else None,
            peer_context_df=peer_context_df if not peer_context_df.empty else None,
            extra_context_dfs=extra_context_dfs or None,
            optimization_metric=optimization_metric,
            max_features_override=max_features_override,
        )
        if result is not None and np.isfinite(result["roc_auc"]):
            results.append(result)

    validation_sort_keys = {
        "roc_auc": ("validation_roc_auc", "roc_auc", "macro_f1", "f1"),
        "f1": ("validation_f1_at_threshold", "f1", "macro_f1", "roc_auc"),
        "macro_f1": ("validation_macro_f1_at_threshold", "macro_f1", "f1", "roc_auc"),
        "f1_lift": ("validation_metric_at_threshold", "f1_lift", "macro_f1_lift", "roc_auc"),
        "macro_f1_lift": ("validation_metric_at_threshold", "macro_f1_lift", "macro_f1", "roc_auc"),
        "precision": ("validation_metric_at_threshold", "precision", "recall", "roc_auc"),
        "recall": ("validation_metric_at_threshold", "recall", "precision", "roc_auc"),
        "accuracy": ("validation_metric_at_threshold", "accuracy", "macro_f1", "roc_auc"),
    }
    tie_breakers = {
        "roc_auc": ("roc_auc", "f1", "precision"),
        "f1": ("f1", "roc_auc", "precision"),
        "macro_f1": ("macro_f1", "f1", "roc_auc"),
        "f1_lift": ("f1_lift", "macro_f1_lift", "roc_auc"),
        "macro_f1_lift": ("macro_f1_lift", "macro_f1", "roc_auc"),
        "precision": ("precision", "recall", "roc_auc"),
        "recall": ("recall", "precision", "roc_auc"),
        "accuracy": ("accuracy", "f1", "roc_auc"),
    }
    sort_keys = (
        validation_sort_keys.get(resolved_sort_by, ("validation_roc_auc", "roc_auc", "macro_f1", "f1"))
        if profile_name
        else tie_breakers.get(resolved_sort_by, ("roc_auc", "f1", "precision"))
    )
    return sorted(
        results,
        key=lambda item: tuple(float(item[key]) for key in sort_keys),
        reverse=True,
    )


def best_target_experiment(
    ticker: str,
    market_df: pd.DataFrame,
    sort_by: str | None = None,
    profile_name: str | None = None,
    max_features_override: int | None = None,
) -> dict[str, Any] | None:
    results = run_target_experiments(
        ticker,
        market_df,
        sort_by=sort_by,
        profile_name=profile_name,
        max_features_override=max_features_override,
    )
    if not results:
        return None

    resolved_metric = (
        sort_by.lower()
        if sort_by
        else get_model_profile(profile_name).optimization_metric if profile_name
        else "roc_auc"
    )
    validation_metric_key = {
        "roc_auc": "validation_roc_auc",
        "f1": "validation_f1_at_threshold",
        "macro_f1": "validation_macro_f1_at_threshold",
        "f1_lift": "validation_metric_at_threshold",
        "macro_f1_lift": "validation_metric_at_threshold",
        "precision": "validation_metric_at_threshold",
        "recall": "validation_metric_at_threshold",
        "accuracy": "validation_metric_at_threshold",
    }.get(resolved_metric, "validation_roc_auc")

    return max(
        results,
        key=lambda item: (
            float(item.get(validation_metric_key, float("-inf"))),
            float(item.get("validation_roc_auc", float("-inf"))),
            float(item.get("macro_f1", float("-inf"))),
            float(item.get("roc_auc", float("-inf"))),
        ),
    )
