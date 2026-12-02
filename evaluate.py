# evaluate.py
# deeper look at the saved model: per-class report + confusion matrix + worst mistakes

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import keras_hub  # noqa: F401  (needed so keras knows the DistilBert classes when loading)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

NAMES = ["bearish", "bullish", "neutral"]

mlflow.set_tracking_uri(os.getenv("MLFLOW_URI", "http://localhost:5001"))
mlflow.set_experiment("finsent")

test_df = pd.read_csv("data/test.csv")
model = keras.saving.load_model("models/finsent.keras")

logits = model.predict(test_df["text"].tolist(), batch_size=64)
probs = keras.ops.convert_to_numpy(keras.ops.softmax(logits, axis=1))
test_df["pred"] = probs.argmax(axis=1)
test_df["confidence"] = probs.max(axis=1)

report = classification_report(test_df["label"], test_df["pred"], target_names=NAMES)
print(report)

with mlflow.start_run(run_name="evaluate"):
    with open("report.txt", "w") as f:
        f.write(report)
    mlflow.log_artifact("report.txt")

    ConfusionMatrixDisplay.from_predictions(test_df["label"], test_df["pred"], display_labels=NAMES)
    plt.savefig("confusion.png", bbox_inches="tight")
    mlflow.log_artifact("confusion.png")

    # confident AND wrong = the most useful rows to read by hand
    wrong = test_df[test_df["label"] != test_df["pred"]].sort_values("confidence", ascending=False)
    wrong.head(25).to_csv("worst_mistakes.csv", index=False)
    mlflow.log_artifact("worst_mistakes.csv")

    # precision vs recall at different confidence cutoffs (course 2, week 3)
    # for trading, a false "bullish" costs real money, so we care most about precision
    # raising the cutoff = fewer calls (lower recall) but more of them right (higher precision)
    rows = []
    for cls in [0, 1]:  # bearish, bullish (the classes we actually trade on)
        for cut in [0.5, 0.6, 0.7, 0.8, 0.9]:
            called = (test_df["pred"] == cls) & (test_df["confidence"] >= cut)
            actual = test_df["label"] == cls
            tp = (called & actual).sum()
            precision = tp / called.sum() if called.sum() else 0.0
            recall = tp / actual.sum() if actual.sum() else 0.0
            rows.append({"class": NAMES[cls], "cutoff": cut, "precision": round(precision, 3),
                         "recall": round(recall, 3), "calls": int(called.sum())})
    pr = pd.DataFrame(rows)
    print(pr.to_string(index=False))
    pr.to_csv("precision_recall.csv", index=False)
    mlflow.log_artifact("precision_recall.csv")
