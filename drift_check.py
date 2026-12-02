# drift_check.py
# compares the labels the live API has been predicting with the label mix in the test set.
# PSI under 0.1 = stable, 0.1 to 0.25 = worth watching, over 0.25 = retrain
#
# usage:
#   aws logs filter-log-events --log-group-name /aws/lambda/finsent-api --region us-east-2 \
#       --filter-pattern '"prediction"' --query 'events[].message' --output text > /tmp/live_logs.txt
#   python drift_check.py /tmp/live_logs.txt

import json
import sys
import numpy as np
import pandas as pd

NAMES = ["bearish", "bullish", "neutral"]


def psi(expected, actual):
    # floor at 0.0001 so a missing label doesn't cause log(0)
    e = np.clip(np.array(expected), 1e-4, None)
    a = np.clip(np.array(actual), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


# label mix in the test set
test_df = pd.read_csv("data/test.csv")
ref = test_df["label"].value_counts(normalize=True).reindex([0, 1, 2], fill_value=0).values

# label mix the API predicted (the aws cli separates messages with tabs)
rows = []
for line in open(sys.argv[1]):
    for chunk in line.strip().split("\t"):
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
