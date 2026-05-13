from __future__ import annotations

"""Реестр моделей и их артефактов в объектном хранилище MinIO.

Модуль отвечает за сериализацию обученных bundle-артефактов, ведение
журнала manifest-записей и promotion candidate-моделей в active.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import joblib

from app.config import get_settings
from app.storage.minio_client import get_json, get_minio_client, put_json


REGISTRY_OBJECT = "registry/model_registry.json"


@dataclass
class ModelManifest:
    """Метаданные сохранённой версии модели, достаточные для поиска и загрузки."""
    model_id: str
    ticker: str
    label: str
    artifact_prefix: str
    metrics: dict[str, float]
    backtest: dict[str, float]
    feature_columns: list[str]
    trained_at: str
    profile: str = "legacy"
    target_summary: str = ""
    model_type: str = "stacking"
    feature_importance: list[dict[str, Any]] = field(default_factory=list)


class ModelRegistry:
    """Управляет жизненным циклом моделей: registry, bundle и promotion."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = get_minio_client()

    def load_registry(self) -> dict[str, Any]:
        """Читает индекс моделей из MinIO или создаёт пустую структуру по умолчанию."""
        try:
            return get_json(self.settings.minio_bucket_models, REGISTRY_OBJECT)
        except Exception:
            return {"models": []}

    def save_registry(self, registry: dict[str, Any]) -> None:
        """Сохраняет индекс моделей обратно в объектное хранилище."""
        put_json(self.settings.minio_bucket_models, REGISTRY_OBJECT, registry)

    def register(self, manifest: ModelManifest) -> None:
        """Добавляет или обновляет manifest конкретной версии модели в общем registry."""
        registry = self.load_registry()
        registry["models"] = [item for item in registry.get("models", []) if item["model_id"] != manifest.model_id]
        registry["models"].append(asdict(manifest))
        self.save_registry(registry)

    def get_latest(self, ticker: str, label: str, profile: str | None = None, allow_legacy: bool = False) -> ModelManifest | None:
        """Ищет последнюю модель по тикеру, роли и ML-профилю."""
        registry = self.load_registry()
        manifests = [
            ModelManifest(**item)
            for item in registry.get("models", [])
            if item["ticker"] == ticker.upper() and item["label"] == label
        ]
        if profile is None:
            return sorted(manifests, key=lambda item: item.trained_at)[-1] if manifests else None

        exact = [item for item in manifests if item.profile == profile]
        if exact:
            return sorted(exact, key=lambda item: item.trained_at)[-1]
        if allow_legacy:
            legacy = [item for item in manifests if item.profile == "legacy"]
            if legacy:
                return sorted(legacy, key=lambda item: item.trained_at)[-1]
        return None

    def activate_candidate_if_better(self, ticker: str, candidate: ModelManifest, profile: str | None = None) -> bool:
        """Продвигает candidate в active, если она проходит пороги качества.

        Решение зависит не от одной метрики, а от набора эвристик:
        Sharpe, ROC-AUC и F1. Для balanced-профиля используются более
        мягкие и прикладные ограничения, чтобы не ухудшить качество
        пользовательских BUY/SELL-сигналов из-за локального роста одной метрики.
        """
        resolved_profile = profile or candidate.profile
        active = self.get_latest(
            ticker,
            self.settings.model_label_active,
            profile=resolved_profile,
            allow_legacy=resolved_profile == "balanced",
        )
        candidate_sharpe = candidate.backtest.get("sharpe_ratio", 0.0)
        active_sharpe = active.backtest.get("sharpe_ratio", 0.0) if active else float("-inf")
        candidate_roc_auc = candidate.metrics.get("roc_auc", 0.0)
        active_roc_auc = active.metrics.get("roc_auc", 0.0) if active else float("-inf")
        candidate_f1 = candidate.metrics.get("f1", 0.0)
        active_f1 = active.metrics.get("f1", 0.0) if active else float("-inf")
        candidate_macro_f1 = candidate.metrics.get("macro_f1", candidate_f1)
        active_macro_f1 = active.metrics.get("macro_f1", active_f1) if active else float("-inf")
        sharpe_improved = candidate_sharpe - active_sharpe >= self.settings.retrain_sharpe_delta
        roc_auc_improved = (
            candidate_roc_auc >= self.settings.promotion_min_roc_auc
            and candidate_roc_auc - active_roc_auc >= self.settings.promotion_roc_auc_delta
        )
        f1_improved = (
            candidate_f1 >= self.settings.promotion_min_f1
            and candidate_f1 - active_f1 >= self.settings.promotion_f1_delta
        )
        if resolved_profile == "balanced":
            balanced_sharpe_guard = (
                True
                if active is None
                else candidate_sharpe >= active_sharpe - self.settings.balanced_promotion_max_sharpe_drop
            )
            balanced_roc_guard = (
                True
                if active is None
                else candidate_roc_auc >= active_roc_auc - self.settings.balanced_promotion_max_roc_auc_drop
            )
            balanced_macro_f1_guard = (
                True
                if active is None
                else candidate_macro_f1 - active_macro_f1 >= self.settings.balanced_promotion_macro_f1_delta
            )
            f1_improved = (
                candidate_f1 >= self.settings.promotion_min_f1
                and candidate_f1 - active_f1 >= self.settings.balanced_promotion_f1_delta
                and balanced_macro_f1_guard
                and balanced_sharpe_guard
                and balanced_roc_guard
            )
        if not sharpe_improved and not roc_auc_improved and not f1_improved:
            return False

        promoted = ModelManifest(
            model_id=f"{candidate.model_id}-active",
            ticker=candidate.ticker,
            label=self.settings.model_label_active,
            artifact_prefix=candidate.artifact_prefix,
            metrics=candidate.metrics,
            backtest=candidate.backtest,
            feature_columns=candidate.feature_columns,
            trained_at=datetime.now(timezone.utc).isoformat(),
            profile=candidate.profile,
            target_summary=candidate.target_summary,
            feature_importance=candidate.feature_importance,
        )
        self.register(promoted)
        return True

    def save_bundle(
        self,
        ticker: str,
        bundle: dict[str, Any],
        metrics: dict[str, float],
        backtest: dict[str, float],
        feature_cols: list[str],
        label: str,
        profile: str = "legacy",
        target_summary: str = "",
        feature_importance: list[dict[str, Any]] | None = None,
    ) -> ModelManifest:
        """Сериализует обученную модель и её метаданные в MinIO и регистрирует manifest."""
        model_id = f"{ticker.lower()}-{profile}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        prefix = f"artifacts/{ticker.upper()}/{model_id}"
        with TemporaryDirectory() as tmp_dir:
            local_path = Path(tmp_dir)
            joblib.dump(bundle["stacking_model"], local_path / "stacking_model.joblib")
            joblib.dump(bundle["feature_scaler"], local_path / "feature_scaler.joblib")
            joblib.dump(bundle["mlp_scaler"], local_path / "mlp_scaler.joblib")
            joblib.dump(bundle["explainers"], local_path / "explainers.joblib")
            metadata = {
                "ticker": ticker.upper(),
                "metrics": metrics,
                "backtest": backtest,
                "feature_columns": feature_cols,
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "profile": profile,
                "target_summary": target_summary,
                "feature_importance": feature_importance or [],
            }
            for optional_key in ("decision_model_name", "decision_threshold", "decision_sell_threshold", "validation_candidates"):
                if optional_key in bundle:
                    metadata[optional_key] = bundle[optional_key]
            (local_path / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            for item in local_path.iterdir():
                self.client.fput_object(self.settings.minio_bucket_models, f"{prefix}/{item.name}", str(item))

        manifest = ModelManifest(
            model_id=model_id,
            ticker=ticker.upper(),
            label=label,
            artifact_prefix=prefix,
            metrics=metrics,
            backtest=backtest,
            feature_columns=feature_cols,
            trained_at=datetime.now(timezone.utc).isoformat(),
            profile=profile,
            target_summary=target_summary,
            feature_importance=feature_importance or [],
        )
        self.register(manifest)
        return manifest

    def load_bundle(self, manifest: ModelManifest) -> dict[str, Any]:
        """Загружает сохранённые артефакты модели из MinIO во временную директорию."""
        with TemporaryDirectory() as tmp_dir:
            local_dir = Path(tmp_dir)
            bundle = {}
            for name in ("stacking_model.joblib", "feature_scaler.joblib", "mlp_scaler.joblib", "explainers.joblib", "metadata.json"):
                target = local_dir / name
                self.client.fget_object(self.settings.minio_bucket_models, f"{manifest.artifact_prefix}/{name}", str(target))
                if name.endswith(".joblib"):
                    bundle[name.replace(".joblib", "")] = joblib.load(target)
                else:
                    bundle["metadata"] = json.loads(target.read_text(encoding="utf-8"))
            return bundle
