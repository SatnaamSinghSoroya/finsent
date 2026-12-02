# app.py
# FastAPI service that serves the sentiment model
# runs the same locally, in Docker, and on AWS Lambda (via Lambda Web Adapter)

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import json
import time
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

NAMES = ["bearish", "bullish", "neutral"]
MODEL_VERSION = os.getenv("MODEL_VERSION", "dev")
FAKE = os.getenv("FAKE_MODEL") == "1"  # tests + CI use a fake model so they don't need the 250MB file
API_KEY = os.getenv("API_KEY")  # set on Lambda. if it's set, /predict needs the matching x-api-key header

app = FastAPI(title="FinSent API", version="1.0")
model = None


def get_model():
    # load once, then reuse (on Lambda this survives between warm requests)
    global model
    if model is None and not FAKE:
        import keras
        import keras_hub  # noqa: F401
        model = keras.saving.load_model(os.getenv("MODEL_PATH", "models/finsent.keras"))
    return model


def predict_probs(texts):
    if FAKE:
        return [[0.1, 0.7, 0.2] for _ in texts]
    import keras
    logits = get_model().predict(texts, verbose=0)
    return keras.ops.convert_to_numpy(keras.ops.softmax(logits, axis=1)).tolist()


class Request(BaseModel):
    headlines: list[str] = Field(min_length=1, max_length=64)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict")
def predict(req: Request, x_api_key: str = Header(default=None)):
    # wrong or missing key gets rejected right here, before tensorflow ever loads.
    # that keeps spam requests to ~1ms each, so a public URL can't run up a bill
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="missing or wrong x-api-key")
    start = time.time()
    results = []
    for text, p in zip(req.headlines, predict_probs(req.headlines)):
        label = NAMES[max(range(3), key=lambda i: p[i])]
        results.append({
            "headline": text,
            "label": label,
            "score": round(p[1] - p[0], 4),  # -1 very bearish, +1 very bullish
            "confidence": round(max(p), 4),
        })
    ms = round((time.time() - start) * 1000, 1)

    # one json line per prediction -> CloudWatch Logs. drift_check.py reads these later
    for r in results:
        print(json.dumps({"event": "prediction", "label": r["label"], "score": r["score"],
                          "confidence": r["confidence"], "chars": len(r["headline"]),
                          "model_version": MODEL_VERSION, "latency_ms": ms}))
    return {"model_version": MODEL_VERSION, "latency_ms": ms, "results": results}
