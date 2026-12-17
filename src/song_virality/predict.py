"""CLI inference entrypoint using the trained scikit-learn Pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

DEFAULT_MODEL_PATH = Path("artifacts/best_model.joblib")

REQUIRED_INPUT_FIELDS = (
    "genre",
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


def predict_track(payload: dict[str, Any], model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Predict virality label and probability for a single track dictionary."""
    missing = [col for col in REQUIRED_INPUT_FIELDS if col not in payload]
    if missing:
        raise ValueError(f"Missing required input fields: {missing}")

    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Trained model not found at {resolved}. Run 'python -m song_virality.train' first."
        )

    pipeline = joblib.load(resolved)
    df = pd.DataFrame([{k: payload[k] for k in REQUIRED_INPUT_FIELDS}])
    prob = float(pipeline.predict_proba(df)[0, 1])
    pred = int(prob >= 0.5)
    return {
        "viral_prediction": pred,
        "label": "Viral" if pred == 1 else "Non-Viral",
        "viral_probability": round(prob, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether a track will go viral from audio features.")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to joblib Pipeline")
    parser.add_argument("--json", type=str, default=None, help="JSON string with track features")
    parser.add_argument("--genre", type=str, default="Pop")
    parser.add_argument("--release-year", type=int, default=2024)
    parser.add_argument("--duration-sec", type=int, default=195)
    parser.add_argument("--danceability", type=float, default=0.78)
    parser.add_argument("--energy", type=float, default=0.80)
    parser.add_argument("--valence", type=float, default=0.70)
    parser.add_argument("--tempo-bpm", type=float, default=122.0)
    parser.add_argument("--acousticness", type=float, default=0.10)
    parser.add_argument("--instrumentalness", type=float, default=0.01)
    parser.add_argument("--speechiness", type=float, default=0.06)
    parser.add_argument("--liveness", type=float, default=0.14)
    parser.add_argument("--loudness-db", type=float, default=-5.5)
    args = parser.parse_args()

    if args.json:
        payload = json.loads(args.json)
    else:
        payload = {
            "genre": args.genre,
            "release_year": args.release_year,
            "duration_sec": args.duration_sec,
            "danceability": args.danceability,
            "energy": args.energy,
            "valence": args.valence,
            "tempo_bpm": args.tempo_bpm,
            "acousticness": args.acousticness,
            "instrumentalness": args.instrumentalness,
            "speechiness": args.speechiness,
            "liveness": args.liveness,
            "loudness_db": args.loudness_db,
        }

    result = predict_track(payload, model_path=args.model)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
