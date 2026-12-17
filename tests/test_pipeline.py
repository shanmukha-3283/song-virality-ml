"""Unit and integration tests for song_virality pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from song_virality.data import make_train_test_split, split_features_target, validate_dataframe
from song_virality.features import AudioFeatureEngineer, build_preprocessor
from song_virality.predict import predict_track


def _sample_df(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    genres = ["Pop", "Rock", "Hip-Hop", "Classical"]
    return pd.DataFrame(
        {
            "track_id": [f"track_{i:04d}" for i in range(n)],
            "track_name": [f"Track {i}" for i in range(n)],
            "artist": [f"Artist {i % 5}" for i in range(n)],
            "genre": [genres[i % len(genres)] for i in range(n)],
            "release_year": rng.integers(2012, 2025, size=n),
            "duration_sec": rng.integers(120, 300, size=n),
            "danceability": rng.uniform(0.1, 0.95, size=n),
            "energy": rng.uniform(0.1, 0.95, size=n),
            "valence": rng.uniform(0.1, 0.95, size=n),
            "tempo_bpm": rng.uniform(70, 160, size=n),
            "acousticness": rng.uniform(0.01, 0.9, size=n),
            "instrumentalness": rng.uniform(0.0, 0.5, size=n),
            "speechiness": rng.uniform(0.02, 0.3, size=n),
            "liveness": rng.uniform(0.05, 0.4, size=n),
            "loudness_db": rng.uniform(-15.0, -2.0, size=n),
            "streams": rng.integers(10_000, 10_000_000, size=n),
            "viral": [1 if i % 3 == 0 else 0 for i in range(n)],
        }
    )


def test_validate_dataframe_rejects_missing_columns() -> None:
    df = _sample_df().drop(columns=["danceability"])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataframe(df)


def test_validate_dataframe_rejects_nulls() -> None:
    df = _sample_df()
    df.loc[0, "energy"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        validate_dataframe(df)


def test_split_excludes_leaky_and_id_columns_by_default() -> None:
    df = _sample_df()
    X, y = split_features_target(df, include_streams=False)
    for forbidden in ("track_id", "track_name", "artist", "streams", "viral"):
        assert forbidden not in X.columns
    assert len(y) == len(df)


def test_feature_engineer_and_unseen_genre_handling() -> None:
    df = _sample_df(40)
    X_train, X_test, y_train, _ = make_train_test_split(df, include_streams=False)
    X_test = X_test.copy()
    X_test.iloc[0, X_test.columns.get_loc("genre")] = "UnseenExperimentalGenre"

    prep = build_preprocessor(include_streams=False, engineer_features=True)
    X_tr_arr = prep.fit_transform(X_train, y_train)
    X_te_arr = prep.transform(X_test)

    assert X_tr_arr.shape[0] == len(X_train)
    assert X_te_arr.shape[0] == len(X_test)
    assert X_tr_arr.shape[1] == X_te_arr.shape[1]
    assert not np.isnan(X_te_arr).any()


def test_audio_feature_engineer_calculations() -> None:
    df = _sample_df(4)
    X, _ = split_features_target(df, include_streams=False)
    eng = AudioFeatureEngineer(include_streams=False, reference_year=2025)
    out = eng.fit_transform(X)
    assert np.allclose(out["duration_min"], X["duration_sec"] / 60.0)
    assert np.allclose(out["dance_valence"], X["danceability"] * X["valence"])
    assert np.allclose(out["track_age"], 2025 - X["release_year"])


def test_predict_track_roundtrip(tmp_path: Path) -> None:
    df = _sample_df(50)
    X_train, _, y_train, _ = make_train_test_split(df, include_streams=False)
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(include_streams=False, engineer_features=True)),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)
    model_file = tmp_path / "model.joblib"
    joblib.dump(pipe, model_file)

    payload = {
        "genre": "Pop",
        "release_year": 2024,
        "duration_sec": 190,
        "danceability": 0.82,
        "energy": 0.79,
        "valence": 0.74,
        "tempo_bpm": 120.0,
        "acousticness": 0.12,
        "instrumentalness": 0.0,
        "speechiness": 0.05,
        "liveness": 0.15,
        "loudness_db": -5.0,
    }
    res = predict_track(payload, model_path=model_file)
    assert res["viral_prediction"] in (0, 1)
    assert res["label"] in ("Viral", "Non-Viral")
    assert 0.0 <= res["viral_probability"] <= 1.0
