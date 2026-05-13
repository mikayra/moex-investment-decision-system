from __future__ import annotations

"""Обучение, валидация и публикация ML-моделей по отдельным тикерам.

Модуль содержит основной конвейер подготовки supervised-выборки,
отбора признаков, оптимизации базовых алгоритмов, сборки стекинга,
оценки качества и сохранения артефактов в реестр моделей.
"""

import logging
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, StackingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

from app.config import get_settings
from app.data.moex import load_additional_context_data, load_peer_market_data, load_reference_market_data
from app.ml.backtest import run_backtest
from app.ml.features import feature_columns, make_supervised_dataset
from app.ml.profiles import build_target_summary, get_model_profile
from app.ml.preprocessing import clean_market_data
from app.ml.registry import ModelManifest, ModelRegistry

LOGGER = logging.getLogger(__name__)


@dataclass
class TrainingArtifacts:
    """Собирает результаты обучения в удобный объект для CLI и Prefect."""
    manifest: ModelManifest
    metrics: dict[str, float]
    backtest: dict[str, float]


def _time_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Делит временной ряд на train/validation/test без перемешивания наблюдений."""
    settings = get_settings()
    n = len(frame)
    test_start = int(n * (1 - settings.test_size))
    val_start = int(test_start * (1 - settings.val_size))
    return frame.iloc[:val_start].copy(), frame.iloc[val_start:test_start].copy(), frame.iloc[test_start:].copy()


def _optimize_catboost(X_train, y_train, X_val, y_val, optimization_metric: str) -> dict[str, Any]:
    settings = get_settings()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 200, 600),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 10, log=True),
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "verbose": False,
            "random_seed": 42,
            "allow_writing_files": False,
            "auto_class_weights": "Balanced",
        }
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False)
        proba = model.predict_proba(X_val)[:, 1]
        return _score_validation(y_val, proba, optimization_metric)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=settings.n_trials_optuna)
    return study.best_params


def _optimize_lgbm(X_train, y_train, X_val, y_val, optimization_metric: str) -> dict[str, Any]:
    settings = get_settings()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "num_leaves": trial.suggest_int("num_leaves", 16, 64),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5, log=True),
            "random_state": 42,
            "verbosity": -1,
            "class_weight": "balanced",
        }
        model = LGBMClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        proba = model.predict_proba(X_val)[:, 1]
        return _score_validation(y_val, proba, optimization_metric)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=settings.n_trials_optuna)
    return study.best_params


def _optimize_mlp(X_train, y_train, X_val, y_val, optimization_metric: str) -> dict[str, Any]:
    settings = get_settings()

    def objective(trial: optuna.Trial) -> float:
        hidden = (
            trial.suggest_int("hidden_1", 32, 128, step=32),
            trial.suggest_int("hidden_2", 16, 64, step=16),
        )
        params = {
            "hidden_layer_sizes": hidden,
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-2, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            "max_iter": 400,
            "early_stopping": True,
            "random_state": 42,
        }
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(**params)),
            ]
        )
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_val)[:, 1]
        return _score_validation(y_val, proba, optimization_metric)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=settings.n_trials_optuna)
    return study.best_params


def _select_feature_subset(
    train_df: pd.DataFrame,
    features: list[str],
    y_train: pd.Series,
    max_features: int,
    correlation_threshold: float,
) -> list[str]:
    """Отбирает устойчивое подмножество признаков по гибридному ранжированию.

    В итоговый скоринг входят mutual information, важность ExtraTrees и
    модуль коэффициента Спирмена с целевой переменной. После ранжирования
    признаки дополнительно прореживаются по корреляции, чтобы уменьшить
    избыточность и риск переобучения.
    """
    if max_features <= 0 and correlation_threshold >= 1:
        return features

    X = train_df[features].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    non_constant = [
        col
        for col in features
        if X[col].nunique(dropna=False) > 1 and float(X[col].std(ddof=0)) > 1e-12
    ]
    if not non_constant:
        return features

    ranking_frames: list[pd.Series] = []
    try:
        scores = mutual_info_classif(X[non_constant], y_train, random_state=42, discrete_features=False)
        mi_scores = pd.Series(scores, index=non_constant, dtype=float)
        if float(mi_scores.max()) > 0:
            ranking_frames.append(mi_scores / float(mi_scores.max()))
    except Exception:
        LOGGER.exception("Mutual information feature ranking failed")

    try:
        selector_model = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        selector_model.fit(X[non_constant], y_train)
        tree_importance = pd.Series(selector_model.feature_importances_, index=non_constant, dtype=float)
        if float(tree_importance.max()) > 0:
            ranking_frames.append(tree_importance / float(tree_importance.max()))
    except Exception:
        LOGGER.exception("ExtraTrees feature ranking failed")

    try:
        target_series = y_train.astype(float)
        rank_corr = X[non_constant].corrwith(target_series, method="spearman").abs().replace([np.inf, -np.inf], np.nan).fillna(0)
        if float(rank_corr.max()) > 0:
            ranking_frames.append(rank_corr / float(rank_corr.max()))
    except Exception:
        LOGGER.exception("Spearman feature ranking failed")

    if ranking_frames:
        combined_scores = pd.concat(ranking_frames, axis=1).fillna(0)
        combined_scores["ensemble_score"] = combined_scores.mean(axis=1)
        ranked = combined_scores.sort_values("ensemble_score", ascending=False).index.tolist()
    else:
        LOGGER.warning("Feature ranking failed for all selectors; falling back to original feature order")
        ranked = non_constant

    corr = X[ranked].corr().abs()
    selected: list[str] = []
    for feature in ranked:
        if selected and float(corr.loc[feature, selected].max()) >= correlation_threshold:
            continue
        selected.append(feature)
        if max_features > 0 and len(selected) >= max_features:
            break

    LOGGER.info(
        "Selected %s/%s features using hybrid ranking and correlation threshold %.2f",
        len(selected),
        len(features),
        correlation_threshold,
    )
    return selected or features


def _build_base_estimators(cat_params, lgbm_params, mlp_params) -> dict[str, Any]:
    settings = get_settings()
    cat_model = CatBoostClassifier(
        **cat_params,
        loss_function="Logloss",
        eval_metric="AUC",
        verbose=False,
        random_seed=42,
        allow_writing_files=False,
        auto_class_weights="Balanced",
    )
    lgbm_model = LGBMClassifier(**lgbm_params, random_state=42, verbosity=-1, class_weight="balanced")

    mlp_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(mlp_params["hidden_1"], mlp_params["hidden_2"]),
                    alpha=mlp_params["alpha"],
                    learning_rate_init=mlp_params["learning_rate_init"],
                    max_iter=400,
                    early_stopping=True,
                    random_state=42,
                ),
            ),
        ]
    )

    models: dict[str, Any] = {
        "catboost": cat_model,
        "lightgbm": lgbm_model,
        "mlp": mlp_pipeline,
    }
    if settings.enable_extra_trees:
        extra_trees = ExtraTreesClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=20,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=42,
        )
        models["extra_trees"] = extra_trees
    return models


def _fit_stacking_classifier(base_models: dict[str, Any], X_train: pd.DataFrame, y_train: pd.Series) -> StackingClassifier:
    """Обучает стекинг над базовыми моделями с временно-устойчивой CV-схемой."""
    n_splits = 4 if len(X_train) >= 2000 else 3
    stacking_model = StackingClassifier(
        estimators=list(base_models.items()),
        final_estimator=LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced",
            C=0.1,
        ),
        cv=KFold(n_splits=n_splits, shuffle=False),
        stack_method="predict_proba",
        passthrough=False,
    )
    stacking_model.fit(X_train, y_train)
    return stacking_model


def _pca_diagnostic(X_train: pd.DataFrame, variance_ratio: float) -> dict[str, float]:
    """Считает диагностические метрики потери информации при PCA-сжатии признаков."""
    pca = PCA(n_components=variance_ratio, random_state=42)
    transformed = pca.fit_transform(X_train)
    restored = pca.inverse_transform(transformed)
    mse = float(np.mean((X_train.to_numpy() - restored) ** 2))
    original_variance = float(np.var(X_train.to_numpy()))
    loss_ratio = 0.0 if original_variance == 0 else mse / original_variance
    return {
        "pca_n_components": float(pca.n_components_),
        "pca_explained_variance": float(np.sum(pca.explained_variance_ratio_)),
        "pca_reconstruction_mse": mse,
        "pca_information_loss_ratio": float(loss_ratio),
    }


def _feature_importance(base_models: dict[str, Any], features: list[str], limit: int = 15) -> list[dict[str, Any]]:
    importances = []
    cat_model = base_models.get("catboost")
    lgbm_model = base_models.get("lightgbm")
    extra_trees = base_models.get("extra_trees")
    if cat_model is not None:
        importances.append(np.asarray(cat_model.get_feature_importance(), dtype=float))
    if lgbm_model is not None:
        importances.append(np.asarray(lgbm_model.feature_importances_, dtype=float))
    if extra_trees is not None:
        importances.append(np.asarray(extra_trees.feature_importances_, dtype=float))
    normalized = []
    for values in importances:
        normalized.append(values / values.max() if values.max() > 0 else values)
    combined = np.mean(normalized, axis=0)
    ranked = sorted(zip(features, combined), key=lambda item: float(item[1]), reverse=True)[:limit]
    return [{"feature": name, "importance": float(value)} for name, value in ranked]


def _naive_metric_baseline(y_true: pd.Series, optimization_metric: str) -> float:
    zeros = np.zeros(len(y_true), dtype=int)
    ones = np.ones(len(y_true), dtype=int)
    if optimization_metric in {"macro_f1", "macro_f1_lift"}:
        return float(
            max(
                f1_score(y_true, zeros, average="macro", zero_division=0),
                f1_score(y_true, ones, average="macro", zero_division=0),
            )
        )
    if optimization_metric in {"f1", "f1_lift"}:
        return float(f1_score(y_true, ones, zero_division=0))
    return 0.0


def _classification_metric(y_true: pd.Series, pred: np.ndarray, optimization_metric: str) -> float:
    if optimization_metric == "f1":
        return float(f1_score(y_true, pred, zero_division=0))
    if optimization_metric == "macro_f1":
        return float(f1_score(y_true, pred, average="macro", zero_division=0))
    if optimization_metric == "f1_lift":
        return float(f1_score(y_true, pred, zero_division=0) - _naive_metric_baseline(y_true, optimization_metric))
    if optimization_metric == "macro_f1_lift":
        return float(
            f1_score(y_true, pred, average="macro", zero_division=0)
            - _naive_metric_baseline(y_true, optimization_metric)
        )
    if optimization_metric == "precision":
        return float(precision_score(y_true, pred, zero_division=0))
    if optimization_metric == "recall":
        return float(recall_score(y_true, pred, zero_division=0))
    if optimization_metric == "accuracy":
        return float(accuracy_score(y_true, pred))
    return float(f1_score(y_true, pred, zero_division=0))


def _best_threshold(y_true: pd.Series, proba: np.ndarray, optimization_metric: str) -> tuple[float, float]:
    best_threshold = 0.5
    best_score = float("-inf")
    for threshold in np.arange(0.35, 0.66, 0.01):
        pred = (proba >= threshold).astype(int)
        score = _classification_metric(y_true, pred, optimization_metric)
        if score > best_score:
            best_threshold = float(threshold)
            best_score = float(score)
    return best_threshold, best_score


def _best_f1_threshold(y_true: pd.Series, proba: np.ndarray) -> tuple[float, float]:
    return _best_threshold(y_true, proba, "f1")


def _score_validation(y_true: pd.Series, proba: np.ndarray, optimization_metric: str) -> float:
    if optimization_metric == "f1":
        _, best_score = _best_threshold(y_true, proba, optimization_metric)
        return best_score
    if optimization_metric in {"macro_f1", "f1_lift", "macro_f1_lift", "precision", "recall", "accuracy"}:
        _, best_score = _best_threshold(y_true, proba, optimization_metric)
        return best_score
    return roc_auc_score(y_true, proba)


def _select_decision_model(
    candidate_models: dict[str, Any],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    optimization_metric: str,
) -> tuple[str, float, dict[str, dict[str, float]]]:
    """Выбирает модель принятия решения и рабочий порог на validation-выборке.

    В ансамбле участвуют как сам стекинг, так и отдельные базовые модели.
    Это позволяет не привязываться жёстко к stacking-голове, если на
    конкретном тикере один из базовых алгоритмов ранжирует события лучше.
    """
    snapshots: dict[str, dict[str, float]] = {}
    for name, model in candidate_models.items():
        val_proba = model.predict_proba(X_val)[:, 1]
        threshold, profile_score = _best_threshold(y_val, val_proba, optimization_metric)
        val_pred = (val_proba >= threshold).astype(int)
        snapshots[name] = {
            "threshold": float(threshold),
            "profile_score": float(profile_score),
            "roc_auc": float(roc_auc_score(y_val, val_proba)),
            "f1": float(f1_score(y_val, val_pred, zero_division=0)),
            "macro_f1": float(f1_score(y_val, val_pred, average="macro", zero_division=0)),
        }

    selected_name = max(
        snapshots,
        key=lambda item: (
            float(snapshots[item]["profile_score"]),
            float(snapshots[item]["macro_f1"]),
            float(snapshots[item]["f1"]),
            float(snapshots[item]["roc_auc"]),
        ),
    )
    return selected_name, float(snapshots[selected_name]["threshold"]), snapshots


def train_for_ticker(
    ticker: str,
    market_df: pd.DataFrame,
    profile_name: str = "balanced",
    target_override: dict[str, Any] | None = None,
    max_features_override: int | None = None,
) -> TrainingArtifacts:
    """Полностью обучает модель для одного тикера и публикует candidate-версию.

    Конвейер включает:
    - очистку и синхронизацию рыночного контекста;
    - формирование supervised-выборки и целевой переменной;
    - отбор признаков;
    - оптимизацию гиперпараметров базовых моделей;
    - сборку ансамбля и выбор решающей модели;
    - расчёт метрик и исторический бэктест;
    - сохранение артефактов и попытку promotion в active.
    """
    settings = get_settings()
    registry = ModelRegistry()
    profile = get_model_profile(profile_name)
    resolved_target_mode = str(target_override.get("target_mode", profile.target_mode)) if target_override else profile.target_mode
    resolved_target_horizon = int(target_override.get("target_horizon", profile.target_horizon)) if target_override else profile.target_horizon
    resolved_target_threshold = float(target_override.get("target_threshold", profile.target_threshold)) if target_override else profile.target_threshold
    resolved_target_volatility_multiplier = (
        float(target_override.get("target_volatility_multiplier", profile.target_volatility_multiplier))
        if target_override
        else profile.target_volatility_multiplier
    )
    resolved_target_summary = build_target_summary(
        resolved_target_mode,
        resolved_target_horizon,
        resolved_target_threshold,
        resolved_target_volatility_multiplier,
    )

    market_df = clean_market_data(market_df)
    market_context_df = load_reference_market_data(
        market_df["time"].min().isoformat(),
        market_df["time"].max().isoformat(),
        settings.default_interval,
        auto_fetch=True,
    )
    if not market_context_df.empty:
        market_context_df = clean_market_data(market_context_df)
    peer_context_df = load_peer_market_data(
        ticker,
        market_df["time"].min().isoformat(),
        market_df["time"].max().isoformat(),
        settings.default_interval,
        auto_fetch=True,
    )
    if not peer_context_df.empty:
        peer_context_df = clean_market_data(peer_context_df)
    extra_context_dfs = load_additional_context_data(
        market_df["time"].min().isoformat(),
        market_df["time"].max().isoformat(),
        settings.default_interval,
        auto_fetch=True,
    )
    extra_context_dfs = {
        alias: clean_market_data(frame)
        for alias, frame in extra_context_dfs.items()
        if frame is not None and not frame.empty
    }
    supervised = make_supervised_dataset(
        market_df,
        target_horizon=resolved_target_horizon,
        target_threshold=resolved_target_threshold,
        target_mode=resolved_target_mode,
        target_volatility_multiplier=resolved_target_volatility_multiplier,
        market_context_df=market_context_df if not market_context_df.empty else None,
        peer_context_df=peer_context_df if not peer_context_df.empty else None,
        extra_context_dfs=extra_context_dfs or None,
    )
    all_features = feature_columns(supervised)
    train_df, val_df, test_df = _time_split(supervised)
    y_train, y_val, y_test = train_df["target"], val_df["target"], test_df["target"]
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
    pca_metrics = _pca_diagnostic(X_train, settings.pca_variance_ratio)

    LOGGER.info("Optimizing CatBoost for %s", ticker)
    cat_params = _optimize_catboost(X_train, y_train, X_val, y_val, profile.optimization_metric)
    LOGGER.info("Optimizing LightGBM for %s", ticker)
    lgbm_params = _optimize_lgbm(X_train, y_train, X_val, y_val, profile.optimization_metric)
    LOGGER.info("Optimizing MLP for %s", ticker)
    mlp_params = _optimize_mlp(X_train, y_train, X_val, y_val, profile.optimization_metric)

    base_models = _build_base_estimators(cat_params, lgbm_params, mlp_params)
    stacking_model = _fit_stacking_classifier(base_models, X_train, y_train)
    base_models = dict(stacking_model.named_estimators_)
    decision_candidates = {"stacking": stacking_model, **base_models}
    decision_model_name, decision_threshold, validation_candidates = _select_decision_model(
        decision_candidates,
        X_val,
        y_val,
        profile.optimization_metric,
    )
    decision_model = decision_candidates[decision_model_name]
    sell_threshold = min(0.45, 1 - decision_threshold)

    val_proba = decision_model.predict_proba(X_val)[:, 1]
    validation_profile_score = float(validation_candidates[decision_model_name]["profile_score"])
    test_proba = decision_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= decision_threshold).astype(int)
    naive_positive_f1_test = float(f1_score(y_test, np.ones(len(y_test), dtype=int), zero_division=0))
    naive_macro_f1_test = _naive_metric_baseline(y_test, "macro_f1")
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_proba)),
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "f1_lift_over_naive": float(f1_score(y_test, test_pred, zero_division=0) - naive_positive_f1_test),
        "macro_f1_lift_over_naive": float(
            f1_score(y_test, test_pred, average="macro", zero_division=0) - naive_macro_f1_test
        ),
        "naive_positive_f1_test": naive_positive_f1_test,
        "naive_macro_f1_test": float(naive_macro_f1_test),
        "decision_threshold": float(decision_threshold),
        "decision_sell_threshold": float(sell_threshold),
        "validation_profile_score": float(validation_profile_score),
        "validation_f1_at_threshold": float(f1_score(y_val, (val_proba >= decision_threshold).astype(int), zero_division=0)),
        "validation_macro_f1_at_threshold": float(
            f1_score(y_val, (val_proba >= decision_threshold).astype(int), average="macro", zero_division=0)
        ),
        "feature_count_all": float(len(all_features)),
        "feature_count_selected": float(len(features)),
        "target_positive_rate_train": float(y_train.mean()),
        "target_positive_rate_val": float(y_val.mean()),
        "target_positive_rate_test": float(y_test.mean()),
        "target_threshold_mean_train": float(train_df["target_threshold_used"].mean()),
        "target_threshold_mean_test": float(test_df["target_threshold_used"].mean()),
        "target_horizon": float(resolved_target_horizon),
        "target_threshold": float(resolved_target_threshold),
        "target_volatility_multiplier": float(resolved_target_volatility_multiplier),
        **pca_metrics,
    }

    test_backtest_df = test_df[["time", "ticker", "close"]].copy()
    test_backtest_df["proba"] = test_proba
    backtest_result = run_backtest(
        test_backtest_df,
        buy_threshold=decision_threshold,
        sell_threshold=sell_threshold,
    )
    backtest = {
        "cumulative_return": backtest_result.cumulative_return,
        "sharpe_ratio": backtest_result.sharpe_ratio,
        "max_drawdown": backtest_result.max_drawdown,
        "win_rate": backtest_result.win_rate,
        "trades": backtest_result.trades,
    }

    explainers = {
        "catboost": shap.TreeExplainer(base_models["catboost"]),
        "lightgbm": shap.TreeExplainer(base_models["lightgbm"]),
        "feature_columns": features,
    }
    bundle = {
        "stacking_model": stacking_model,
        "feature_scaler": scaler,
        "mlp_scaler": base_models["mlp"].named_steps["scaler"],
        "explainers": explainers,
        "decision_model_name": decision_model_name,
        "decision_threshold": float(decision_threshold),
        "decision_sell_threshold": float(sell_threshold),
        "validation_candidates": validation_candidates,
    }
    importance = _feature_importance(base_models, features)
    manifest = registry.save_bundle(
        ticker=ticker,
        bundle=bundle,
        metrics=metrics,
        backtest=backtest,
        feature_cols=features,
        label=settings.model_label_candidate,
        profile=profile.name,
        target_summary=resolved_target_summary,
        feature_importance=importance,
    )
    registry.activate_candidate_if_better(ticker, manifest, profile=profile.name)
    return TrainingArtifacts(manifest=manifest, metrics=metrics, backtest=backtest)
