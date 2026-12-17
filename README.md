# Song Virality ML Pipeline

End-to-end, leakage-free machine learning pipeline that predicts whether a music track will go viral (`viral` ∈ `{0, 1}`) from pre-release audio features and genre metadata across 10,000 tracks.

Built with **Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, and pytest** — structured as an installable package with automated validation, 5-fold stratified cross-validation, hyperparameter tuning, leakage ablation, genre slice analysis, and CLI inference.

---

## Architecture

```mermaid
flowchart LR
    A["KaggleHub / CSV<br/>(10,000 tracks)"] --> B["Schema & Null<br/>Validation"]
    B --> C["Stratified Split<br/>80% Train / 20% Test"]
    C --> D["AudioFeatureEngineer<br/>(Interactions & Ratios)"]
    D --> E["ColumnTransformer<br/>StandardScaler + OneHot"]
    E --> F["5-Fold Stratified CV<br/>& RandomizedSearchCV"]
    F --> G["Artifacts & Reports<br/>joblib + metrics.json + PNGs"]
    G --> H["CLI Inference<br/>song_virality.predict"]
```

---

## Key Engineering Findings

### 1. Fixing Target & Preprocessing Leakage
A naive baseline on this dataset often leaves `streams` inside the feature matrix and fits `StandardScaler` before `train_test_split`. Per the dataset specification, `streams` is a post-release co-target generated with viral-boosted multipliers (`5.86M` mean streams for viral tracks vs `0.47M` for non-viral).

Moving preprocessing strictly inside `sklearn.pipeline.Pipeline` after the stratified split and removing `streams` yields an honest **pre-release** benchmark:

| Feature Regime | Model | Test Accuracy | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **With `streams` (Leaky)** | LogisticRegression + PCA | 0.8300 | 0.7629 | 0.9088 | 0.8498 |
| **With `streams` (Leaky)** | HistGradientBoosting | 0.8340 | 0.7659 | 0.9082 | 0.8451 |
| **Pre-Release (No Leakage)** | LogisticRegression + PCA | 0.7160 | 0.5749 | 0.7910 | 0.6443 |
| **Pre-Release (No Leakage)** | HistGradientBoosting | 0.7240 | 0.5959 | 0.7876 | 0.6082 |

![PCA Variance & Leakage Ablation](reports/figures/02_pca_scree_and_leakage.png)

---

### 2. Model Comparison (Pre-Release Features, 5-Fold Stratified CV)

All models are trained on 8,000 tracks with 5-fold `StratifiedKFold` CV and evaluated on a held-out 2,000-track test split (`36.05%` viral positive rate). Confidence intervals are computed via 1,000 bootstrap resamples.

| Model | CV ROC-AUC (mean ± std) | Test ROC-AUC (95% CI) | Test PR-AUC | Test F1 | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression (Engineered)** | **0.7918 ± 0.0102** | **0.8082** (0.791–0.826) | **0.6615** | **0.6663** | 0.7180 |
| HistGradientBoosting (Tuned) | 0.7813 ± 0.0092 | 0.7988 (0.781–0.817) | 0.6322 | 0.6113 | **0.7310** |
| RandomForest + PCA(95%) | 0.7698 ± 0.0060 | 0.7936 (0.775–0.812) | 0.6216 | 0.5902 | 0.7285 |
| RandomForest (Engineered) | 0.7739 ± 0.0074 | 0.7922 (0.773–0.810) | 0.6206 | 0.5960 | 0.7275 |
| LogisticRegression + PCA(95%) | 0.7784 ± 0.0087 | 0.7911 (0.772–0.810) | 0.6441 | 0.6439 | 0.6980 |
| HistGradientBoosting (Default) | 0.7720 ± 0.0087 | 0.7876 (0.768–0.806) | 0.6082 | 0.5959 | 0.7240 |
| Dummy (Majority Baseline) | 0.5000 ± 0.0000 | 0.5000 | 0.3605 | 0.0000 | 0.6395 |

> **Why Logistic Regression wins here:** With `class_weight="balanced"` and domain-engineered audio ratios (`energy_loudness`, `dance_valence`, `acoustic_energy_ratio`, `duration_min`, `track_age`), the regularized linear boundary aligns well with the dataset's smooth weighted audio + genre virality signal, reaching **0.7809 recall** on viral tracks.

---

## Visual Diagnostics

### Target Balance & Genre Skew
![Target & Genre Virality](reports/figures/01_target_and_genre_virality.png)

### ROC & Precision-Recall Curves
![ROC and PR Curves](reports/figures/03_model_roc_pr_curves.png)

### Confusion Matrix & Permutation Feature Importance
Permutation importance on the held-out test set confirms `genre` (`+0.110` AUC drop), `danceability` (`+0.028`), `energy` (`+0.012`), `acousticness` (`+0.012`), and `valence` (`+0.012`) drive virality.

![Confusion Matrix & Importances](reports/figures/04_confusion_and_feature_importance.png)

### Genre Slice Error Analysis
High-prevalence genres (`Latin`, `Hip-Hop`, `Pop`) reach `0.76–0.80` F1, whereas rare-positive genres (`Classical`, `Jazz`, `Indie` with 1–13% viral rate) achieve `0.87–0.99` accuracy but low F1 under a single global `0.50` probability cutoff.

![Genre Slice Performance](reports/figures/05_genre_slice_performance.png)

---

## Project Structure

```text
song-virality-ml/
├── artifacts/
│   ├── best_model.joblib          # Serialized sklearn Pipeline (Engineer -> ColumnTransformer -> LR)
│   └── model_metadata.json
├── notebooks/
│   └── song_virality_pipeline.ipynb
├── reports/
│   ├── metrics.json               # Full CV, test, bootstrap CI, ablation & slice metrics
│   └── figures/                   # Generated evaluation charts
├── src/song_virality/
│   ├── data.py                    # KaggleHub loader, schema validation, stratified split
│   ├── features.py                # AudioFeatureEngineer & ColumnTransformer pipeline
│   ├── train.py                   # 5-fold CV, RandomizedSearchCV, ablation, artifact export
│   ├── evaluate.py                # Metrics, bootstrap CI, slice evaluation & plotting
│   └── predict.py                 # CLI inference using saved joblib Pipeline
├── tests/
│   └── test_pipeline.py           # Unit & integration tests (schema, leakage, transforms, CLI)
├── .env.example
├── .gitignore
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Setup Environment
```bash
git clone https://github.com/shanmukha-3283/song-virality-ml.git
cd song-virality-ml

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

### 2. Run Unit Tests
```bash
pytest -v
```

### 3. Train & Regenerate Reports
```bash
python -m song_virality.train
```
*(Downloads `vedauv/what-makes-a-song-go-viral-10000-tracks` via `kagglehub`, or pass `--csv /path/to/viral_songs.csv`.)*

### 4. Run CLI Inference
```bash
python -m song_virality.predict \
  --genre Pop \
  --danceability 0.85 \
  --energy 0.82 \
  --acousticness 0.08
```
Example output:
```json
{
  "viral_prediction": 1,
  "label": "Viral",
  "viral_probability": 0.8528
}
```

---

## Roadmap
- **Per-Genre Threshold Calibration:** Optimize decision thresholds per genre slice to improve recall/F1 on low-prevalence genres (`Country`, `Indie`, `Jazz`).
- **API & Container Serving:** Wrap `predict_track()` in a FastAPI endpoint with Pydantic validation and a lightweight Dockerfile.
- **SHAP Interpretability:** Add local SHAP waterfall explanations for individual track predictions alongside global permutation importances.
