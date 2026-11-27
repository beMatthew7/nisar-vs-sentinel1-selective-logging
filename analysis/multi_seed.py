"""Repeat the Random Forest classification with 10 random seeds and report mean +- std of every metric.

Why: with only ~200 polygons, one Random Forest run depends on chance (each tree is grown on a random
bootstrap sample with random feature subsets). Accuracy and detection at 5 % false alarms moved by up to
0.08 between two library versions, so the report should give the mean over several seeds, not one run.

Same data, filters, features, spatial 5-fold CV (10 km blocks) and model settings as run_experiment.py;
only random_state changes (0..9). The fold split itself is deterministic (GroupKFold).

Run:  python analysis/multi_seed.py [--seeds 10]
Writes analysis/results/multi_seed_runs.csv     one row per model and seed
       analysis/results/multi_seed_summary.csv  mean, std, min, max per model and metric
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
A = ap.parse_args()

CHANGE = ("_diff", "_diff_p10", "_diff_p90", "_diff_std", "_frac_drop", "_frac_rise")
SENSORS = {"L": ("HH", "HV", "HHcov", "HVcov", "RFDI"), "C": ("VV", "VH", "VVcov", "VHcov", "mRFDI")}

# ---------------------------------------------------------------- same data as run_experiment.py
df = pd.read_csv(HERE / "features_nisar.csv", parse_dates=["view_date"])
s1 = pd.read_csv(HERE / "features_s1.csv").drop(columns=["label", "view_date", "n_pixels"], errors="ignore")
df = df.merge(s1, on="poly_id", how="inner")
df = df[(df.forest_frac >= 0.9) & (df.view_date >= "2026-08-01")].reset_index(drop=True)
y = df.label.values
blocks = (np.floor(df.x_m / 10000).astype(int).astype(str) + "_" + np.floor(df.y_m / 10000).astype(int).astype(str))
folds = list(GroupKFold(5).split(df, y, groups=blocks))


def cols(sensor):
    return [c for c in df.columns if c.endswith(CHANGE) and c.split("_")[0] in SENSORS[sensor]
            and df[c].notna().mean() > 0.9]


models = {"L-band (HH only)": [c for c in cols("L") if c.startswith("HH")],
          "L-band (HH + HV + RFDI)": cols("L"),
          "C-band (VV + VH + mRFDI)": cols("C"),
          "C + L": cols("C") + cols("L"),
          "placebo: L-band HH, before vs before": ["HH_placebo"]}


def run(c, seed):
    X = df[c].fillna(df[c].median())
    p = np.zeros(len(df))
    for tr, te in folds:
        rf = RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=-1)
        p[te] = rf.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    pred = p >= 0.5
    tp, fn = (pred & (y == 1)).sum(), (~pred & (y == 1)).sum()
    fp, tn = (pred & (y == 0)).sum(), (~pred & (y == 0)).sum()
    thr = np.quantile(p[y == 0], 0.95)                                   # threshold giving 5 % false alarms
    return {"accuracy": (tp + tn) / len(y), "precision": tp / max(tp + fp, 1), "recall": tp / (tp + fn),
            "F1": 2 * tp / max(2 * tp + fp + fn, 1), "AUC": roc_auc_score(y, p),
            "detection_at_5%FAR": (p[y == 1] > thr).mean()}


rows = []
for seed in range(A.seeds):
    for name, c in models.items():
        rows.append({"seed": seed, "model": name, "n_features": len(c), **run(c, seed)})
    print(f"seed {seed} done")
runs = pd.DataFrame(rows)
runs.to_csv(RES / "multi_seed_runs.csv", index=False)

metrics = ["accuracy", "precision", "recall", "F1", "AUC", "detection_at_5%FAR"]
summ = runs.groupby("model", sort=False)[metrics].agg(["mean", "std", "min", "max"])
summ.columns = [f"{m}_{s}" for m, s in summ.columns]
summ.to_csv(RES / "multi_seed_summary.csv")

# differences between models, seed by seed (same folds, same seed -> paired)
w = runs.pivot(index="seed", columns="model", values="AUC")
diff = pd.DataFrame({"AUC C - L": w["C-band (VV + VH + mRFDI)"] - w["L-band (HH + HV + RFDI)"],
                     "AUC C+L - C": w["C + L"] - w["C-band (VV + VH + mRFDI)"],
                     "AUC C+L - L": w["C + L"] - w["L-band (HH + HV + RFDI)"]})

print(f"\n{int(y.sum())} logging, {int((y == 0).sum())} control, {A.seeds} seeds. Mean +- std over seeds:")
for name in models:
    r = runs[runs.model == name]
    print(f"  {name:38s}" + "  ".join(f"{m} {r[m].mean():.3f}+-{r[m].std():.3f}" for m in ["accuracy", "AUC", "detection_at_5%FAR"]))
print("\nAUC differences over seeds (mean, min, max):")
print(diff.agg(["mean", "min", "max"]).T.round(3).to_string())
print("\nSaved results/multi_seed_runs.csv, results/multi_seed_summary.csv")
