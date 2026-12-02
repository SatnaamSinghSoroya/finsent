# train.py
# fine-tunes DistilBERT (KerasHub, TensorFlow backend) on financial headlines
# logs everything to MLflow and saves the model to models/finsent.keras

import os
os.environ["KERAS_BACKEND"] = "tensorflow"  # must be set before keras is imported

import json
import keras
import keras_hub
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

# knobs (change these and re-run, MLflow will keep track)
PRESET = os.getenv("PRESET", "distil_bert_base_en_uncased")
SEQ_LEN = 64      # headlines are short, 64 tokens is plenty
BATCH = 32
EPOCHS = int(os.getenv("EPOCHS", "3"))
LR = 2e-5         # small lr, we are nudging a pretrained model not training from zero
QUICK = os.getenv("QUICK") == "1"  # QUICK=1 uses a tiny slice to smoke test the script

mlflow.set_tracking_uri(os.getenv("MLFLOW_URI", "http://localhost:5001"))
mlflow.set_experiment("finsent")

train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/val.csv")
test_df = pd.read_csv("data/test.csv")
train_df = train_df.sample(frac=1.0, random_state=42)  # shuffle! the csv is sorted by label
if QUICK:
    train_df, val_df, test_df = train_df.sample(n=256, random_state=0), val_df[:64], test_df[:64]

# neutral is most of the data, so weight the rare classes up
weights = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=train_df["label"])
class_weight = {i: float(w) for i, w in enumerate(weights)}


# tiny self-written callback so every epoch shows up as a chart in MLflow
class MlflowLogger(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        mlflow.log_metrics({k: float(v) for k, v in (logs or {}).items()}, step=epoch)


preprocessor = keras_hub.models.DistilBertTextClassifierPreprocessor.from_preset(
    PRESET, sequence_length=SEQ_LEN
)
model = keras_hub.models.DistilBertTextClassifier.from_preset(
    PRESET, num_classes=3, preprocessor=preprocessor
)
model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=LR, weight_decay=0.01),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

with mlflow.start_run(run_name=f"distilbert-{EPOCHS}ep"):
    mlflow.log_params({
        "preset": PRESET, "seq_len": SEQ_LEN, "batch": BATCH,
        "epochs": EPOCHS, "lr": LR, "class_weight": json.dumps(class_weight),
    })

    model.fit(
        x=train_df["text"].tolist(),
        y=train_df["label"].values,
        validation_data=(val_df["text"].tolist(), val_df["label"].values),
        batch_size=BATCH,
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=[
            MlflowLogger(),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True),
        ],
    )

    # final score on data the model never saw during training or tuning
    logits = model.predict(test_df["text"].tolist(), batch_size=BATCH)
    preds = logits.argmax(axis=1)
    acc = accuracy_score(test_df["label"], preds)
    f1 = f1_score(test_df["label"], preds, average="macro")
    mlflow.log_metrics({"test_accuracy": acc, "test_macro_f1": f1})
    print(f"distilbert acc={acc:.3f} macro_f1={f1:.3f}")

    os.makedirs("models", exist_ok=True)
    model.save("models/finsent.keras")
    # keras keeps the optimizer state (2x the weights) in the file, which serving doesn't need.
    # reloading with compile=False drops it, then we save again: about 1/3 the size, same predictions
    keras.saving.load_model("models/finsent.keras", compile=False).save("models/finsent.keras")
    mlflow.log_artifact("models/finsent.keras", artifact_path="model")
    mlflow.set_tag("stage", "candidate")  # promote to "production" by hand in the UI once happy
