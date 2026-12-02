# app.py
# FastAPI service for the sentiment model. the same code runs locally, in Docker and on AWS Lambda

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import json
import time
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

NAMES = ["bearish", "bullish", "neutral"]
MODEL_VERSION = os.getenv("MODEL_VERSION", "dev")
FAKE = os.getenv("FAKE_MODEL") == "1"  # tests use a fake model so they don't need the 256MB file
API_KEY = os.getenv("API_KEY")         # if set, /predict requires a matching x-api-key header

app = FastAPI(title="FinSent API", version="1.0")
model = None


def predict_probs(texts):
    global model
    if FAKE:
        return [[0.1, 0.7, 0.2] for _ in texts]
    import keras
    if model is None:
        # load on the first request only, then keep it in memory for the next ones
        import keras_hub  # noqa: F401
        model = keras.saving.load_model(os.getenv("MODEL_PATH", "models/finsent.keras"))
    logits = model.predict(texts, verbose=0)
    return keras.ops.convert_to_numpy(keras.ops.softmax(logits, axis=1)).tolist()


class Request(BaseModel):
    headlines: list[str] = Field(min_length=1, max_length=64)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict")
def predict(req: Request, x_api_key: str = Header(default=None)):
    # reject bad keys before loading tensorflow, so unwanted requests cost almost nothing
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="missing or wrong x-api-key")
    start = time.time()
    results = []
    for text, p in zip(req.headlines, predict_probs(req.headlines)):
        results.append({
            "headline": text,
            "label": NAMES[p.index(max(p))],
            "score": round(p[1] - p[0], 4),  # -1 = very bearish, +1 = very bullish
            "confidence": round(max(p), 4),
        })
    ms = round((time.time() - start) * 1000, 1)

    # one json line per prediction. on Lambda these go to CloudWatch, where drift_check.py reads them
    for r in results:
        print(json.dumps({"event": "prediction", "label": r["label"], "score": r["score"],
                          "confidence": r["confidence"], "chars": len(r["headline"]),
                          "model_version": MODEL_VERSION, "latency_ms": ms}))
    return {"model_version": MODEL_VERSION, "latency_ms": ms, "results": results}
