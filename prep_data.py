# prep_data.py
# grabs the twitter financial news dataset and splits it into train / val / test csvs

import pandas as pd
from datasets import load_dataset

LABELS = {0: "bearish", 1: "bullish", 2: "neutral"}

ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
train_df = ds["train"].to_pandas()
valid_df = ds["validation"].to_pandas()

# the dataset only ships train + validation, so cut validation in half to get a real test set
valid_df = valid_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
half = len(valid_df) // 2
val_df = valid_df[:half]
test_df = valid_df[half:]

# quick cleanup: strip links since they carry no sentiment,
# then drop rows that were ONLY a link (they'd be empty and break TF-IDF)
def clean(df):
    df = df.copy()
    df["text"] = df["text"].str.replace(r"https?://\S+", "", regex=True).str.strip()
    return df[df["text"].str.len() > 0]

train_df, val_df, test_df = clean(train_df), clean(val_df), clean(test_df)

train_df.to_csv("data/train.csv", index=False)
val_df.to_csv("data/val.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print("train", len(train_df), "val", len(val_df), "test", len(test_df))
print(train_df["label"].map(LABELS).value_counts(normalize=True))  # class balance check
