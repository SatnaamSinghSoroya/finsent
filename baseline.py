# baseline.py
# classic ML baselines: TF-IDF + logistic regression, and TF-IDF + XGBoost (boosted trees)
# the deep learning model has to beat these or it is not worth deploying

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

# TF-IDF turns each headline into a long row of word scores (the "features")
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
x_train = vec.fit_transform(train_df["text"])
x_test = vec.transform(test_df["text"])


def score(name, preds, params):
    acc = accuracy_score(test_df["label"], preds)
    f1 = f1_score(test_df["label"], preds, average="macro")  # macro f1 so the small classes count
    mlflow.log_params(params)
    mlflow.log_metrics({"test_accuracy": acc, "test_macro_f1": f1})
    print(f"{name} acc={acc:.3f} macro_f1={f1:.3f}")


# 1. logistic regression (course 1): softmax over 3 classes, C is the inverse of lambda
#    smaller C = stronger L2 regularization = simpler model
with mlflow.start_run(run_name="baseline-tfidf-logreg"):
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    clf.fit(x_train, train_df["label"])
    score("logreg", clf.predict(x_test), {"model": "tfidf+logreg", "C": 1.0})

# 2. XGBoost (course 2, week 4): hundreds of small decision trees, each one fixing
#    the mistakes of the trees before it
with mlflow.start_run(run_name="baseline-tfidf-xgboost"):
    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist")
    weights = compute_sample_weight("balanced", train_df["label"])  # same idea as class_weight
    xgb.fit(x_train, train_df["label"], sample_weight=weights)
    score("xgboost", xgb.predict(x_test), {"model": "tfidf+xgboost", "n_estimators": 300, "max_depth": 6})
