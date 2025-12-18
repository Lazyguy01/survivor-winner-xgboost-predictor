# Survivor Season 49 Winner Predictor (XGBoost)

Reproducible XGBoost modeling pipeline built on historical *Survivor* Seasons 1–48 (`survivorpy`) to forecast Season 49 winner probabilities.

## Methodology (`huhu.py`)
- Extracts top-five surviving contestant metrics per season (outlast score, advantages, tribal councils attended, votes received)
- Trains an `XGBClassifier` on historical finalist profiles
- Combines model probabilities with late-game confessional narrative counts and renormalizes predictions into `submission.csv`

## Run
```bash
pip install numpy pandas xgboost survivorpy
python huhu.py
```
