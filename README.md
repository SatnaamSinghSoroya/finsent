# FinSent: Financial News Sentiment AI with an MLOps Pipeline

FinSent fine-tunes a DistilBERT Transformer (TensorFlow / Keras 3 / KerasHub) to classify financial headlines as **bearish, bullish or neutral**, evaluates the signal with a look-ahead-safe trading backtest, and serves the model as a containerized FastAPI service on **AWS Lambda**, with experiment tracking in MLflow and CI on GitHub Actions.

![CI](https://github.com/SatnaamSinghSoroya/finsent/actions/workflows/ci.yml/badge.svg)

## Architecture

| Stage | What happens | Tools |
|---|---|---|
| Data | ~12k labeled financial headlines, cleaned and split into train / val / test | Hugging Face `datasets`, pandas |
| Baselines | Classic models that the deep model must beat | scikit-learn, XGBoost |
| Deep model | DistilBERT fine-tuned with class weights and early stopping | TensorFlow 2.21, Keras 3, KerasHub |
| Tracking | Every run's parameters, metrics and artifacts | MLflow (Docker) |
| Evaluation | Per-class report, confusion matrix, precision/recall by cutoff, bias/variance diagnosis | scikit-learn, matplotlib |
| Backtest | Scores 26,840 analyst headlines and paper-trades the signal vs buy-and-hold | yfinance, pandas, SciPy |
| Serving | REST API with input validation, API key auth and structured JSON logs | FastAPI, Pydantic, pytest |
| Deployment | One Docker image, pushed to ECR, run on Lambda behind a Function URL | Docker, AWS ECR, Lambda, Lambda Web Adapter |
| Operations | CI on every push, CloudWatch logs, PSI drift check | GitHub Actions, CloudWatch |

## Results

### Model quality (held-out test set, 1,194 headlines)

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + logistic regression | 0.804 | 0.755 |
| TF-IDF + XGBoost | 0.785 | 0.722 |
| **Fine-tuned DistilBERT** | **0.869** | **0.841** |

Macro F1 is the headline metric because the classes are imbalanced (about 65% neutral, 20% bullish, 15% bearish), so a model that always predicted "neutral" would already score about 65% accuracy.

**Why XGBoost lost to logistic regression:** gradient-boosted trees are strongest on dense, table-style data, while TF-IDF turns text into thousands of sparse columns where a linear model tends to do better.

Per-class results for DistilBERT:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Bearish | 0.75 | 0.86 | 0.80 |
| Bullish | 0.77 | 0.87 | 0.81 |
| Neutral | 0.94 | 0.87 | 0.91 |

Recall exceeds precision on the rare classes because class weighting pushes the model to call them more readily. Raising the confidence cutoff to 0.9 lifts precision to 0.857 (bearish) and 0.863 (bullish) at the cost of recall (0.735 and 0.749).

### Bias / variance diagnosis

| | Macro F1 |
|---|---|
| Train (2,000-headline sample) | 0.944 |
| Validation | 0.829 |
| Gap | 0.115 |

The gap indicates **mild high variance (overfitting)**. Validation loss was still falling at epoch 3 and the model generalizes well to the test set, so it was kept; next steps would be stronger weight decay or more labeled data. Note: the training accuracy Keras prints during `fit()` is measured with dropout active and understates true training performance, which is why the diagnosis is run separately in inference mode.

### Trading backtest (30 large-cap US stocks, Jan 2016 to May 2020)

26,840 analyst headlines were scored and shifted forward one day to avoid look-ahead bias. Trades are taken when the sentiment score (P(bullish) minus P(bearish)) exceeds 0.8 in absolute value, held for one day, with 10 bps cost per side.

| Variant | Total return | Sharpe | Trades |
|---|---|---|---|
| Long/short, with costs | -68.4% | -0.95 | 1,710 |
| Long/short, no costs | +43.6% | 0.46 | 1,710 |
| Long only, with costs | -19.9% | -0.12 | 1,035 |
| Long only, no costs | +150.4% | 1.05 | 1,035 |
| *Equal-weight buy and hold* | *+126.5%* | *0.97* | n/a |

Information coefficient: **0.0088 (p = 0.37)**.

**Conclusion:** the model reads headlines accurately, but the sentiment of public analyst headlines does **not** reliably predict next-day returns; the IC is statistically indistinguishable from zero, consistent with this information being priced in quickly. Losses come mainly from transaction costs (removing them turns -68% into +44%) and from short positions during a strong bull market. The best-looking variant (long only, no costs) mostly reflects market exposure, assumes zero costs, and was one of several variants tried, so it is not evidence of a tradeable edge.

## Engineering notes

- **Model size:** Keras 3 ignored `include_optimizer=False` and saved the AdamW optimizer state alongside the weights (767 MB). Reloading with `compile=False` and re-saving reduced the serving model to **256 MB** with identical predictions.
- **Unshuffled training data:** the source CSV is sorted by label and Keras ignores `shuffle=True` for `tf.data` inputs, so the training rows are shuffled explicitly before `fit()`.
- **pandas 3 datetime resolution:** headline dates (microseconds) and price dates (seconds) could not be joined; both are normalized to `datetime64[ns]`. Scored headlines are cached so backtest variants rerun in seconds.
- **macOS port conflict:** AirPlay Receiver occupies port 5000, so MLflow is exposed on `127.0.0.1:5001`.
- **API key protection:** with a public Function URL and a low account concurrency limit, requests without a valid `x-api-key` are rejected in ~0.13 s, before TensorFlow loads, so unauthenticated traffic cannot run up compute costs.

## Deployment and cost

| Metric | Value |
|---|---|
| Container image | 1.03 GB (compressed) in ECR, us-east-2 |
| Lambda memory / timeout | 3,008 MB / 300 s |
| First-ever cold start | ~131 s (image layers pulled lazily from ECR on first use) |
| Later cold start (after image caching) | ~97 s |
| Warm request, 1 headline | ~2.3 s end to end |
| Warm request, batch of 30 headlines | ~4.5 to 6.5 s (about 0.2 s per headline) |
| Unauthorized request | ~0.13 s, HTTP 401 |
| Local (M3 MacBook Air) | 5.9 s cold, 0.42 s warm |
| Estimated monthly cost | about $0.10 (ECR storage); Lambda usage stays within the always-free tier |

## Monitoring: prediction drift (PSI)

Every prediction is written to CloudWatch Logs as a JSON line. `drift_check.py` compares the live mix of predicted labels against the held-out test set using the Population Stability Index (PSI < 0.1 stable, 0.1 to 0.25 watch, > 0.25 retrain), the same metric banks use to monitor credit models.

| Scenario | Live mix (bearish / bullish / neutral) | PSI | Verdict |
|---|---|---|---|
| Reference (test set labels) | 0.16 / 0.19 / 0.65 | n/a | n/a |
| Normal traffic (61 random test headlines) | 0.18 / 0.23 / 0.59 | 0.014 | Stable |
| Simulated sell-off (30 bearish-only headlines) | 0.87 / 0.00 / 0.13 | 3.412 | Alert: retrain |

```bash
aws logs filter-log-events --log-group-name /aws/lambda/finsent-api --region us-east-2 \
  --start-time $(( ($(date +%s) - 3600) * 1000 )) --filter-pattern '"prediction"' \
  --query 'events[].message' --output text > /tmp/live_logs.txt
python drift_check.py /tmp/live_logs.txt
```

## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # on macOS also: brew install libomp
docker compose up -d                     # MLflow at http://localhost:5001
python prep_data.py
python baseline.py
python train.py                          # QUICK=1 EPOCHS=1 for a smoke test
python evaluate.py
python diagnose.py
python backtest.py                       # needs data/raw_analyst_ratings.csv (Kaggle)
FAKE_MODEL=1 pytest -q
uvicorn app:app --port 8080
```

Backtest variants: `COST=0`, `LONG_ONLY=1`, `THRESHOLD=0.5` can be set as environment variables.

## Data sources

- [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (MIT license): 9,540 train / 1,194 validation / 1,194 test after removing link-only rows.
- [Daily Financial News for 6000+ Stocks](https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests) (CC0): `raw_analyst_ratings.csv`.
- Daily prices from Yahoo Finance via `yfinance`.

## Limitations and next steps

- Survivorship bias: the 30 tickers are companies that still exist today.
- 2016 to 2020 was a strong bull market, which penalizes short positions.
- Analyst headlines are a narrow news source; intraday reaction (minutes after publication) is a more promising horizon than next-day returns.
- Cold starts (~97 s) are the main serving weakness; converting the model to a lighter runtime (LiteRT / ONNX) and slimming the image would cut them substantially.
- Planned: Terraform for the AWS stack, GitHub Actions deployment via OIDC, and scheduled drift monitoring.

*Research project for educational purposes only; not investment advice.*
