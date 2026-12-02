# drift_check.py
# compares what the live API is predicting vs what the model saw on the test set
# uses PSI (population stability index), the same metric banks use to monitor credit models
#   PSI < 0.1  fine | 0.1 - 0.25  keep an eye on it | > 0.25  retrain
# usage:
#   aws logs filter-log-events --log-group-name /aws/lambda/finsent-api \
#       --filter-pattern '"prediction"' --query 'events[].message' --output text > live_logs.txt
#   python drift_check.py live_logs.txt

import json
import sys
import numpy as np
import pandas as pd

NAMES = ["bearish", "bullish", "neutral"]


def psi(expected, actual):
    # small floor so we never divide by zero or take log(0)
    e = np.clip(np.array(expected), 1e-4, None)
    a = np.clip(np.array(actual), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


# reference = label mix in our held-out test set
test_df = pd.read_csv("data/test.csv")
ref = test_df["label"].value_counts(normalize=True).reindex([0, 1, 2], fill_value=0).values

# live = label mix of what the API actually predicted
rows = []
for line in open(sys.argv[1]):
    for chunk in line.strip().split("\t"):  # aws cli puts several messages on one line, tab separated
        if '"prediction"' in chunk:
            rows.append(json.loads(chunk))
live = pd.DataFrame(rows)
live_mix = live["label"].value_counts(normalize=True).reindex(NAMES, fill_value=0).values

score = psi(ref, live_mix)
print("reference mix:", {n: round(float(x), 3) for n, x in zip(NAMES, ref)})
print("live mix:     ", {n: round(float(x), 3) for n, x in zip(NAMES, live_mix)})
print(f"PSI = {score:.3f}  avg confidence = {live['confidence'].mean():.3f}  n = {len(live)}")
if score > 0.25:
    print("ALERT: big shift, time to retrain")
elif score > 0.1:
    print("WARN: moderate shift")
else:
    print("OK: stable")
