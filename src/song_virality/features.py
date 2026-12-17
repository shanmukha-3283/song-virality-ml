"""Feature engineering and scikit-learn preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from song_virality.data import AUDIO_NUMERIC_COLS, CATEGORICAL_COLS

ENGINEERED_COLS = (
    "duration_min",
    "energy_loudness",
    "dance_valence",
    "acoustic_energy_ratio",
    "track_age",
)


class AudioFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-inspired audio and temporal features inside a sklearn Pipeline."""

    def __init__(self, include_streams: bool = False, reference_year: int = 2025) -> None:
        self.include_streams = include_streams
        self.reference_year = reference_year

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> AudioFeatureEngineer:
        self.input_columns_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["duration_min"] = out["duration_sec"] / 60.0
        # Shift loudness_db from ~[-20, 0] dB to [0, 1] scale before interaction
        out["energy_loudness"] = out["energy"] * np.clip((out["loudness_db"] + 20.0) / 20.0, 0.0, 1.5)
        out["dance_valence"] = out["danceability"] * out["valence"]
        out["acoustic_energy_ratio"] = out["acousticness"] / (out["energy"] + 0.05)
        out["track_age"] = self.reference_year - out["release_year"]

        if self.include_streams and "streams" in out.columns:
            out["log_streams"] = np.log1p(np.clip(out["streams"], 0, None))
        return out


def get_feature_columns(include_streams: bool = False, engineer_features: bool = True) -> tuple[list[str], list[str]]:
    """Return numeric and categorical column lists for ColumnTransformer."""
    num_cols = list(AUDIO_NUMERIC_COLS)
    if include_streams:
        num_cols.append("streams")
    if engineer_features:
        num_cols.extend(ENGINEERED_COLS)
        if include_streams:
            num_cols.append("log_streams")
    return num_cols, list(CATEGORICAL_COLS)


def build_preprocessor(include_streams: bool = False, engineer_features: bool = True) -> Pipeline:
    """Build an end-to-end preprocessing pipeline safe from train/test leakage."""
    num_cols, cat_cols = get_feature_columns(
        include_streams=include_streams,
        engineer_features=engineer_features,
    )
    col_transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )

    steps: list[tuple[str, BaseEstimator]] = []
    if engineer_features:
        steps.append(("engineer", AudioFeatureEngineer(include_streams=include_streams)))
    steps.append(("columns", col_transformer))
    return Pipeline(steps=steps)
