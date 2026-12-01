"""
Trains a multinomial logistic regression on data/features.csv (made by
features.py) and exports it as model.json, so the Lambda function can run
predictions with plain Python (no scikit-learn, no Lambda layers needed).

Run locally, from the folder that has data/features.csv:
  python train_export.py
Then put the resulting model.json next to lambda_function.py before zipping.
"""
import json
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["home_form", "away_form", "home_gd", "away_gd", "home_rest", "away_rest"]
REST_CAP = 10  # keeps season-break gaps (e.g. 80 days) from skewing the model

df = pd.read_csv("data/features.csv")
df["home_rest"] = df["home_rest"].clip(upper=REST_CAP)
df["away_rest"] = df["away_rest"].clip(upper=REST_CAP)

X, y = df[FEATURES], df["result"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler().fit(X_tr)
clf = LogisticRegression(max_iter=1000).fit(scaler.transform(X_tr), y_tr)
acc = clf.score(scaler.transform(X_te), y_te)
print(f"Held-out accuracy: {acc:.3f}")

model = {
    "features": FEATURES,
    "rest_cap": REST_CAP,
    "classes": list(clf.classes_),          # e.g. ["A", "D", "H"]
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "coef": clf.coef_.tolist(),             # one row per class
    "intercept": clf.intercept_.tolist(),
    "test_accuracy": round(acc, 4),
    "trained_rows": int(len(df)),
}
with open("model.json", "w") as f:
    json.dump(model, f, indent=2)
print("Saved model.json")
