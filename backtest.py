# backtest.py
# does the sentiment score predict next-day stock returns?
# scores analyst headlines, builds one signal per stock per day, paper-trades it and compares to buy and hold

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import keras_hub  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# META isn't included because the dataset lists it under its old ticker, FB
TICKERS = ["AAPL", "MSFT", "AMZN", "NVDA", "ORCL", "GOOGL", "NFLX", "TSLA", "AMD", "INTC",
           "JPM", "BAC", "GS", "MS", "C", "WFC", "XOM", "CVX", "PFE", "JNJ",
           "MRK", "KO", "PEP", "WMT", "HD", "DIS", "BA", "CAT", "NKE", "MCD"]
START, END = "2016-01-01", "2020-06-01"
THRESHOLD = float(os.getenv("THRESHOLD", "0.8"))  # only trade when the score is this strong (score runs -1 to +1)
COST = float(os.getenv("COST", "0.0010"))         # 0.1% per trade for fees and slippage

mlflow.set_tracking_uri(os.getenv("MLFLOW_URI", "http://localhost:5001"))
mlflow.set_experiment("finsent")

# 1. headlines from kaggle's "Daily Financial News for 6000+ Stocks" (raw_analyst_ratings.csv)
news = pd.read_csv("data/raw_analyst_ratings.csv")
news = news[news["stock"].isin(TICKERS)].copy()
news["date"] = pd.to_datetime(news["date"], utc=True, format="mixed").dt.tz_localize(None).dt.normalize()
news = news[(news["date"] >= START) & (news["date"] < END)]
# some timestamps in this dataset are a day early, so act on every headline one day later.
# that way we never trade on news before it was public
news["signal_date"] = news["date"] + pd.Timedelta(days=1)
print("headlines:", len(news))

# 2. score = P(bullish) - P(bearish). scoring takes ~8 min, so the scores are saved
#    to data/scored.csv (delete that file after retraining the model)
if os.path.exists("data/scored.csv"):
    news = pd.read_csv("data/scored.csv", parse_dates=["date", "signal_date"])
else:
    model = keras.saving.load_model("models/finsent.keras")
    logits = model.predict(news["headline"].astype(str).tolist(), batch_size=128)
    probs = keras.ops.convert_to_numpy(keras.ops.softmax(logits, axis=1))
    news["score"] = probs[:, 1] - probs[:, 0]
    news[["stock", "date", "signal_date", "score"]].to_csv("data/scored.csv", index=False)

# 3. one signal per stock per day (average of that day's headlines)
signal = news.groupby(["stock", "signal_date"])["score"].mean().reset_index()

# 4. daily closing prices, saved to csv after the first download
if os.path.exists("data/prices.csv"):
    prices = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
else:
    import yfinance as yf
    prices = yf.download(TICKERS, start=START, end=END, auto_adjust=True)["Close"]
    prices.to_csv("data/prices.csv")

# pandas 3 can store dates at different precisions, which breaks the merge below,
# so put both date columns on the same one
prices.index = pd.to_datetime(prices.index).astype("datetime64[ns]")
signal["signal_date"] = signal["signal_date"].astype("datetime64[ns]")

# next-day return: buy at today's close, sell at tomorrow's close
fwd = prices.pct_change().shift(-1).stack().rename("fwd_ret").reset_index()
fwd.columns = ["trade_date", "stock", "fwd_ret"]

# weekend and holiday news gets traded on the next trading day
calendar = pd.DataFrame({"trade_date": prices.index})
signal = pd.merge_asof(signal.sort_values("signal_date"), calendar,
                       left_on="signal_date", right_on="trade_date", direction="forward")
df = signal.merge(fwd, on=["trade_date", "stock"]).dropna()

# 5. information coefficient: rank correlation between the signal and the next-day return
ic, ic_p = spearmanr(df["score"], df["fwd_ret"])
print(f"IC={ic:.4f} (p={ic_p:.4f})  rows={len(df)}")

# 6. paper trade: buy strong bullish, short strong bearish, pay costs going in and out
df["position"] = np.where(df["score"] > THRESHOLD, 1, np.where(df["score"] < -THRESHOLD, -1, 0))
if os.getenv("LONG_ONLY") == "1":
    df["position"] = df["position"].clip(lower=0)  # no shorts
trades = df[df["position"] != 0].copy()
trades["pnl"] = trades["position"] * trades["fwd_ret"] - 2 * COST
daily = trades.groupby("trade_date")["pnl"].mean().reindex(prices.index, fill_value=0.0)  # 0 on days with no trades

bench = prices.pct_change().mean(axis=1).fillna(0)  # buy and hold the same 30 stocks, equal weight


def stats(r):
    equity = (1 + r).cumprod()  # growth of $1
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0
    max_dd = (equity / equity.cummax() - 1).min()
    return equity, float(sharpe), float(max_dd), float(equity.iloc[-1] - 1)


eq, sharpe, mdd, total = stats(daily)
beq, bsharpe, bmdd, btotal = stats(bench)
hit_rate = float((trades["pnl"] > 0).mean()) if len(trades) else 0.0

print(f"strategy: total={total:.2%} sharpe={sharpe:.2f} max_dd={mdd:.2%} hit_rate={hit_rate:.2%} trades={len(trades)}")
print(f"benchmark: total={btotal:.2%} sharpe={bsharpe:.2f} max_dd={bmdd:.2%}")

with mlflow.start_run(run_name="backtest"):
    mlflow.log_params({"threshold": THRESHOLD, "cost_bps": COST * 1e4, "tickers": len(TICKERS),
                       "long_only": os.getenv("LONG_ONLY") == "1"})
    mlflow.log_metrics({
        "ic": float(ic), "sharpe": sharpe, "max_drawdown": mdd, "total_return": total,
        "hit_rate": hit_rate, "n_trades": len(trades), "bench_sharpe": bsharpe,
    })
    plt.figure(figsize=(9, 4))
    plt.plot(eq.index, eq.values, label="sentiment strategy")
    plt.plot(beq.index, beq.values, label="buy and hold")
    plt.legend()
    plt.title("Growth of $1")
    plt.savefig("equity_curve.png", bbox_inches="tight")
    mlflow.log_artifact("equity_curve.png")
