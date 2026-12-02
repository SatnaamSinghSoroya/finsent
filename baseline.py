# baseline.py
# two simple models on TF-IDF word features: logistic regression and XGBoost
# these set the score the DistilBERT model needs to beat

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

mlflow.set_tracking_uri("http://localhost:5001")
mlflow.set_experiment("finsent")

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

# turn each headline into word scores (single words and word pairs)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
x_train = vec.fit_transform(train_df["text"])
x_test = vec.transform(test_df["text"])


def score(name, preds, params):
    acc = accuracy_score(test_df["label"], preds)
    f1 = f1_score(test_df["label"], preds, average="macro")  # every label counts equally
    mlflow.log_params(params)
    mlflow.log_metrics({"test_accuracy": acc, "test_macro_f1": f1})
    print(f"{name} acc={acc:.3f} macro_f1={f1:.3f}")


# balanced weights so the smaller bearish and bullish groups matter as much as neutral
with mlflow.start_run(run_name="baseline-tfidf-logreg"):
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    clf.fit(x_train, train_df["label"])
    score("logreg", clf.predict(x_test), {"model": "tfidf+logreg", "C": 1.0})

with mlflow.start_run(run_name="baseline-tfidf-xgboost"):
    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist")
    weights = compute_sample_weight("balanced", train_df["label"])
    xgb.fit(x_train, train_df["label"], sample_weight=weights)
    score("xgboost", xgb.predict(x_test), {"model": "tfidf+xgboost", "n_estimators": 300, "max_depth": 6})
