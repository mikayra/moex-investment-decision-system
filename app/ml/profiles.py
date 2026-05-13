from __future__ import annotations

from dataclasses import dataclass


def build_target_summary(
    target_mode: str,
    target_horizon: int,
    target_threshold: float,
    target_volatility_multiplier: float,
) -> str:
    if target_mode == "fixed":
        return f"рост более {target_threshold:.2%} за {target_horizon} часовые свечи"
    if target_mode == "triple_barrier":
        return (
            "значимое движение вверх или вниз вне нейтральной зоны "
            f"за {target_horizon} часовых свечей"
        )
    if target_mode == "volatility_adjusted":
        return (
            "рост выше динамического порога по волатильности "
            f"(множитель {target_volatility_multiplier:.2f}) за {target_horizon} свечей"
        )
    if target_mode == "direction":
        return f"направление цены через {target_horizon} часовых свечей"
    return f"прогноз движения цены за {target_horizon} свечей"


@dataclass(frozen=True)
class ModelProfile:
    name: str
    display_name: str
    description: str
    target_mode: str
    target_horizon: int
    target_threshold: float
    target_volatility_multiplier: float
    optimization_metric: str

    @property
    def target_summary(self) -> str:
        return build_target_summary(
            self.target_mode,
            self.target_horizon,
            self.target_threshold,
            self.target_volatility_multiplier,
        )


MODEL_PROFILES: dict[str, ModelProfile] = {
    "balanced": ModelProfile(
        name="balanced",
        display_name="Balanced",
        description="Более частые и интерпретируемые сигналы, ориентир на F1 и практические BUY/SELL решения.",
        target_mode="triple_barrier",
        target_horizon=8,
        target_threshold=0.002,
        target_volatility_multiplier=0.35,
        optimization_metric="macro_f1_lift",
    ),
    "roc": ModelProfile(
        name="roc",
        display_name="ROC",
        description="Профиль для поиска сильных апсайдов с упором на ROC-AUC и ранжирование редких мощных движений.",
        target_mode="fixed",
        target_horizon=4,
        target_threshold=0.006,
        target_volatility_multiplier=0.35,
        optimization_metric="roc_auc",
    ),
}


def available_model_profiles() -> list[ModelProfile]:
    return list(MODEL_PROFILES.values())


def get_model_profile(profile_name: str | None) -> ModelProfile:
    key = (profile_name or "balanced").strip().lower()
    if key not in MODEL_PROFILES:
        raise ValueError(f"Неизвестный ML-профиль: {profile_name}")
    return MODEL_PROFILES[key]
