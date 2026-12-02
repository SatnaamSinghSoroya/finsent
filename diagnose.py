# diagnose.py
# bias vs variance check + learning curve (course 2, week 3: "advice for applying ML")
#   high bias     = bad on train AND val  -> model too simple, train longer / bigger model
#   high variance = good on train, bad on val -> overfitting, more data / more regularization

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import keras_hub  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

mlflow.set_tracking_uri(os.getenv("MLFLOW_URI", "http://localhost:5001"))
mlflow.set_experiment("finsent")

train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/val.csv")

# 1. bias / variance for DistilBERT: compare error on train vs val
model = keras.saving.load_model("models/finsent.keras")
sample = train_df.sample(n=min(2000, len(train_df)), random_state=0)  # 2k is enough to estimate
train_f1 = f1_score(sample["label"], model.predict(sample["text"].tolist(), verbose=0).argmax(1), average="macro")
val_f1 = f1_score(val_df["label"], model.predict(val_df["text"].tolist(), verbose=0).argmax(1), average="macro")
gap = train_f1 - val_f1
print(f"train macro F1={train_f1:.3f}  val macro F1={val_f1:.3f}  gap={gap:.3f}")

# rough rules of thumb (the "baseline level" here is the baseline.py score you wrote down)
if val_f1 < 0.75 and gap < 0.05:
    verdict = "high bias: model is underfitting, try more epochs or a larger SEQ_LEN"
elif gap > 0.08:
    verdict = "high variance: overfitting, try fewer epochs, more weight decay, or more data"
else:
    verdict = "looks balanced"
print(verdict)

# 2. learning curve: train the fast logreg baseline on growing slices of data
#    if val error is still dropping at the end, more data would help
sizes = [500, 1000, 2000, 4000, 6000, len(train_df)]
sizes = [s for s in sizes if s <= len(train_df)]
train_err, val_err = [], []
for n in sizes:
    part = train_df[:n]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(vec.fit_transform(part["text"]), part["label"])
    train_err.append(1 - f1_score(part["label"], clf.predict(vec.transform(part["text"])), average="macro"))
    val_err.append(1 - f1_score(val_df["label"], clf.predict(vec.transform(val_df["text"])), average="macro"))

plt.figure(figsize=(7, 4))
plt.plot(sizes, train_err, marker="o", label="train error")
plt.plot(sizes, val_err, marker="o", label="val error")
plt.xlabel("training examples")
plt.ylabel("1 - macro F1")
plt.title("Learning curve (logreg baseline)")
plt.legend()
plt.savefig("learning_curve.png", bbox_inches="tight")

with mlflow.start_run(run_name="diagnose"):
    mlflow.log_metrics({"train_macro_f1": train_f1, "val_macro_f1": val_f1, "gap": gap})
    mlflow.set_tag("verdict", verdict)
    mlflow.log_artifact("learning_curve.png")
