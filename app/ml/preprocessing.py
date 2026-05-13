from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class MissingValueHandler(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy()
        for col in ("open", "high", "low", "close"):
            if col in frame.columns:
                frame[col] = frame[col].ffill()
        if "volume" in frame.columns:
            frame["volume"] = frame["volume"].fillna(0)
        return frame


class OutlierClipper(BaseEstimator, TransformerMixin):
    def __init__(self, quantile_low: float = 0.01, quantile_high: float = 0.99):
        self.quantile_low = quantile_low
        self.quantile_high = quantile_high
        self.bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, X, y=None):
        frame = X.copy()
        for col in frame.select_dtypes(include=["number"]).columns:
            self.bounds_[col] = (
                frame[col].quantile(self.quantile_low),
                frame[col].quantile(self.quantile_high),
            )
        return self

    def transform(self, X):
        frame = X.copy()
        for col, (lower, upper) in self.bounds_.items():
            frame[col] = frame[col].clip(lower=lower, upper=upper)
        return frame


def clean_market_data(df: pd.DataFrame) -> pd.DataFrame:
    handler = MissingValueHandler()
    clipper = OutlierClipper()
    frame = handler.fit_transform(df)
    return clipper.fit(frame).transform(frame)

