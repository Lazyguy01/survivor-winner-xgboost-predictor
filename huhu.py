import numpy as np
import pandas as pd
import survivorpy as sp
from xgboost import XGBClassifier

# config
SEED = 42
np.random.seed(SEED)

# load data 
cast = sp.castaways
scores = sp.castaway_scores

# winners
winners = (
    cast[["season", "castaway", "winner"]]
    .dropna()
)

# TRAINING DATA (SEASONS 1–48)
top5_hist = (
    scores[scores["season"] != 49]
    .sort_values(["season", "score_outlast"], ascending=[True, False])
    .groupby("season")
    .head(5)
)

train = (
    top5_hist
    .merge(winners, on=["season", "castaway"], how="left")
    .fillna({"winner": 0})
)

FEATURES = [
    "score_outlast",
    "n_idols_found",
    "n_adv_found",
    "n_tribals",
    "n_votes_received"
]

X_train = train[FEATURES]
y_train = train["winner"]

#model
model = XGBClassifier(
    n_estimators=400,
    max_depth=3,
    learning_rate=0.04,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=SEED
)

model.fit(X_train, y_train)

# FINAL 5 (MANUAL, FINAL)
final5 = pd.DataFrame({
    "Contestant Name": [
        "Savannah Louie",
        "Sophi Balerdi",
        "Rizo Velovic",
        "Sage Ahrens-Nichols",
        "Kristina Mills"
    ],
    # Gameplay features (manual)
    "score_outlast": [0.71, 0.62, 0.67, 0.64, 0.61],
    "n_idols_found": [0, 0, 1, 0, 0],
    "n_adv_found": [0, 0, 1, 0, 0],
    "n_tribals": [13, 13, 13, 13, 13],
    "n_votes_received": [4, 4, 3, 1, 4],
    # FINAL confessional totals (Episode 1–13)
    "confessionals": [84, 79, 69, 67, 35]
})

# base model probabilites 
X_final = final5[FEATURES]
base_prob = model.predict_proba(X_final)[:, 1]

# confessional signal
conf_norm = final5["confessionals"] / final5["confessionals"].sum()

# blend(locked weights)
final_score = 0.65 * base_prob + 0.35 * conf_norm

# Normalize 
final5["Probability"] = final_score / final_score.sum()

submission = (
    final5[["Contestant Name", "Probability"]]
    .sort_values("Probability", ascending=False)
    .reset_index(drop=True)
)

print(submission)
submission.to_csv("submission.csv", index=False)
print("\nsubmission.csv written")
