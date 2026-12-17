"""Data loading, schema validation, and leakage-free train/test splitting."""

from __future__ import annotations

import os
from pathlib import Path

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_SLUG = "vedauv/what-makes-a-song-go-viral-10000-tracks"
TARGET_COL = "viral"
ID_COLS = ("track_id", "track_name", "artist")
LEAKY_COLS = ("streams",)

AUDIO_NUMERIC_COLS = (
    "release_year",
    "duration_sec",
    "danceability",
    "energy",
    "valence",
    "tempo_bpm",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "loudness_db",
)
CATEGORICAL_COLS = ("genre",)
REQUIRED_COLS = set(ID_COLS) | set(AUDIO_NUMERIC_COLS) | set(CATEGORICAL_COLS) | set(LEAKY_COLS) | {TARGET_COL}


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required schema, null counts, and binary target domain."""
    missing_cols = sorted(REQUIRED_COLS - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    null_counts = df[list(REQUIRED_COLS)].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Unexpected missing values detected: {cols_with_nulls}")

    unique_targets = set(df[TARGET_COL].unique().tolist())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Target column '{TARGET_COL}' must be binary {{0, 1}}, got {unique_targets}")

    return df.drop_duplicates(subset=["track_id"]).reset_index(drop=True)


def load_dataset(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load viral_songs.csv from explicit path, DATA_PATH env var, or kagglehub."""
    candidate = csv_path or os.getenv("DATA_PATH")
    if candidate:
        resolved = Path(candidate)
    else:
        dataset_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
        resolved = dataset_dir / "viral_songs.csv"

    if not resolved.exists():
        raise FileNotFoundError(f"Could not locate dataset file at: {resolved}")

    df = pd.read_csv(resolved)
    return validate_dataframe(df)


def split_features_target(
    df: pd.DataFrame,
    include_streams: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features X and target y, dropping identifiers and optional leaky columns."""
    drop_cols = list(ID_COLS) + [TARGET_COL]
    if not include_streams:
        drop_cols.extend(LEAKY_COLS)

    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y


def make_train_test_split(
    df: pd.DataFrame,
    include_streams: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test split prior to any preprocessing fit."""
    X, y = split_features_target(df, include_streams=include_streams)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
