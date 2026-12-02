"""Bootstrap confidence intervals for the classification AUCs and for the differences between sensors.

Reads the out-of-fold probabilities saved by run_experiment.py (results/oof_predictions.csv), so the point
estimates here are exactly those of results/classification.csv: no model is retrained.
The polygons are resampled 2000 times to get 95 % intervals.

Run (after run_experiment.py):  python analysis/bootstrap_ci.py   -> analysis/results/bootstrap_ci.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RES = Path(__file__).resolve().parent / "results"
NAMES = {"L": "L-band (HH + HV + RFDI)", "C": "C-band (VV + VH + mRFDI)", "C+L": "C + L",
         "placebo": "placebo: L-band HH, before vs before"}

oof = pd.read_csv(RES / "oof_predictions.csv")
y = oof.label.values
P = {k: oof[col].values for k, col in NAMES.items() if col in oof}

rng = np.random.default_rng(0)
boot = {k: [] for k in P}
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    if y[i].min() == y[i].max():
        continue                                                     # a resample with one class has no AUC
    for k in P:
        boot[k].append(roc_auc_score(y[i], P[k][i]))
B = pd.DataFrame(boot)

rows = [{"quantity": f"AUC {k}", "value": roc_auc_score(y, P[k]), "lo": B[k].quantile(.025), "hi": B[k].quantile(.975)}
        for k in P]
for a, b in [("C", "L"), ("C+L", "C"), ("C+L", "L")]:
    if a in P and b in P:
        d = B[a] - B[b]
        rows.append({"quantity": f"AUC {a} - AUC {b}", "value": roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]),
                     "lo": d.quantile(.025), "hi": d.quantile(.975)})
out = pd.DataFrame(rows)
out.to_csv(RES / "bootstrap_ci.csv", index=False)
print(f"{int(y.sum())} logging, {int((y == 0).sum())} control")
print(out.round(3).to_string(index=False))
