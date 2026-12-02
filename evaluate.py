# evaluate.py
# per-label report, confusion matrix, worst mistakes, and precision / recall at different cutoffs

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import keras_hub  # noqa: F401  (needed to load the saved DistilBERT model)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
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
    mlflow.log_text(report, "report.txt")

    ConfusionMatrixDisplay.from_predictions(test_df["label"], test_df["pred"], display_labels=NAMES)
    plt.savefig("confusion.png", bbox_inches="tight")
    mlflow.log_artifact("confusion.png")

    # wrong predictions the model was most sure about
    wrong = test_df[test_df["label"] != test_df["pred"]].sort_values("confidence", ascending=False)
    wrong.head(25).to_csv("worst_mistakes.csv", index=False)
    mlflow.log_artifact("worst_mistakes.csv")

    # for bearish and bullish: how often the model is right (precision) and how many
    # real cases it catches (recall) if we only count predictions above each confidence cutoff
    rows = []
    for cls in [0, 1]:
        actual = test_df["label"] == cls
        for cut in [0.5, 0.6, 0.7, 0.8, 0.9]:
            called = (test_df["pred"] == cls) & (test_df["confidence"] >= cut)
            right = (called & actual).sum()
            rows.append({"class": NAMES[cls], "cutoff": cut,
                         "precision": round(right / max(called.sum(), 1), 3),
                         "recall": round(right / max(actual.sum(), 1), 3),
                         "calls": int(called.sum())})
    pr = pd.DataFrame(rows)
    print(pr.to_string(index=False))
    pr.to_csv("precision_recall.csv", index=False)
    mlflow.log_artifact("precision_recall.csv")
