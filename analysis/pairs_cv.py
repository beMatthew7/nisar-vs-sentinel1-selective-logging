"""B1: cross-validation that keeps every control in the same fold as its source logging polygon.

Why: a control is a copy of a logging polygon moved 3-15 km, with the same shape and the same DETER date.
With 10 km blocks alone, a polygon and its controls can fall into different blocks and be split between
training and test; the model could then learn "this shape / this date window" instead of "logging".
The previous bootstrap also resampled single polygons, ignoring these pairs and the spatial blocks.

Here every polygon gets the 10 km block of its SOURCE logging polygon (a control takes the block of the
polygon it was copied from). GroupKFold(5) never splits a block between training and test, so a logging
polygon and its controls are always on the same side, and the bootstrap resamples whole blocks. Everything else (data, features, models) is as in multi_seed.py.

Run:  python analysis/pairs_cv.py "deter_brasilia_dataset/deter-amz-deter-public.shp" [--seeds 10]
Writes analysis/results/pairs_cv_runs.csv       one row per model and seed
       analysis/results/pairs_cv_summary.csv    mean, std, min, max per model and metric
       analysis/results/pairs_cv_bootstrap.csv  95 % intervals, bootstrap over blocks (mean of all seeds)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from common import load_polygons

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("shp", help="DETER shapefile (same as for pixel_features_nisar.py)")
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--block-km", type=float, default=10, help="size of the spatial blocks")
A = ap.parse_args()
BLOCK = A.block_km * 1000
TAG = "" if A.block_km == 10 else f"_b{A.block_km:g}"     # suffix of the output files

CHANGE = ("_diff", "_diff_p10", "_diff_p90", "_diff_std", "_frac_drop", "_frac_rise")
SENSORS = {"L": ("HH", "HV", "HHcov", "HVcov", "RFDI"), "C": ("VV", "VH", "VVcov", "VHcov", "mRFDI")}

# ---------------------------------------------------------------- same data as run_experiment.py
df = pd.read_csv(HERE / "features_nisar.csv", parse_dates=["view_date"])
s1 = pd.read_csv(HERE / "features_s1.csv").drop(columns=["label", "view_date", "n_pixels"], errors="ignore")
df = df.merge(s1, on="poly_id", how="inner")
df = df[(df.forest_frac >= 0.9) & (df.view_date >= "2026-08-01")].reset_index(drop=True)
y = df.label.values

# ---------------------------------------------------------------- source polygon of every control
load_polygons_cached = load_polygons(A.shp)                          # same seed -> same control ids
_, controls = load_polygons_cached
source = dict(zip(controls.poly_id, controls.source))
df["source"] = [pid if pid.startswith("P") else source.get(pid) for pid in df.poly_id]
assert df.source.notna().all(), "some control ids not found: were the controls regenerated differently?"
pd.DataFrame({"poly_id": df.poly_id, "source": df.source}).to_csv(RES / "control_sources.csv", index=False)

# ---------------------------------------------------------------- groups = 10 km block of the SOURCE polygon
# A logging polygon and its controls get the block of the logging polygon, so a pair is never split.
# (Linking "same block OR same pair" chains half of the data into one group, so it is not used.)
logging, _ = load_polygons_cached
cen = logging.to_crs(32722).geometry.centroid                         # same UTM zone as x_m, y_m
src_xy = dict(zip(logging.poly_id, zip(cen.x, cen.y)))
df["block"] = [f"{int(src_xy[s][0] // BLOCK)}_{int(src_xy[s][1] // BLOCK)}" for s in df.source]
df["group"] = df.block
sizes = df.groupby("group").size()
print(f"{int(y.sum())} logging, {int((y == 0).sum())} control")
print(f"groups (10 km block of the source polygon): {sizes.size}, largest {sizes.max()} polygons, "
      f"median {sizes.median():.0f}")
folds = list(GroupKFold(5).split(df, y, groups=df.group))
fold_of = np.empty(len(df), int)
for k, (_, te) in enumerate(folds):
    fold_of[te] = k
own_block = [f"{int(x // BLOCK)}_{int(yy // BLOCK)}" for x, yy in zip(df.x_m, df.y_m)]
block_fold = dict(zip(df.group, fold_of))                            # fold of the polygons grouped in each block
cross = [i for i, b in enumerate(own_block) if b in block_fold and block_fold[b] != fold_of[i]]
print(f"controls lying in a block whose polygons are in another fold: {len(cross)} of {int((y == 0).sum())}")
for k, (tr, te) in enumerate(folds):
    print(f"  fold {k}: test {len(te)} polygons ({int(y[te].sum())} logging)")


def cols(sensor):
    return [c for c in df.columns if c.endswith(CHANGE) and c.split("_")[0] in SENSORS[sensor]
            and df[c].notna().mean() > 0.9]


models = {"L-band (HH only)": [c for c in cols("L") if c.startswith("HH")],
          "L-band (HH + HV + RFDI)": cols("L"),
          "C-band (VV + VH + mRFDI)": cols("C"),
          "C + L": cols("C") + cols("L"),
          "placebo: L-band HH, before vs before": ["HH_placebo"]}


def oof(c, seed):
    X = df[c]
    p = np.zeros(len(df))
    for tr, te in folds:
        med = X.iloc[tr].median()                                    # imputation fitted on the training fold only
        rf = RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=-1)
        rf.fit(X.iloc[tr].fillna(med), y[tr])
        p[te] = rf.predict_proba(X.iloc[te].fillna(med))[:, 1]
    return p


def metrics(p):
    pred = p >= 0.5
    tp, fn = (pred & (y == 1)).sum(), (~pred & (y == 1)).sum()
    fp, tn = (pred & (y == 0)).sum(), (~pred & (y == 0)).sum()
    thr = np.quantile(p[y == 0], 0.95)                               # threshold giving 5 % false alarms
    return {"accuracy": (tp + tn) / len(y), "precision": tp / max(tp + fp, 1), "recall": tp / (tp + fn),
            "F1": 2 * tp / max(2 * tp + fp + fn, 1), "AUC": roc_auc_score(y, p),
            "detection_at_5%FAR": (p[y == 1] > thr).mean()}


rows, PSUM = [], {}
for seed in range(A.seeds):
    for name, c in models.items():
        p = oof(c, seed)
        PSUM[name] = PSUM.get(name, 0) + p
        rows.append({"seed": seed, "model": name, "n_features": len(c), **metrics(p)})
    print(f"seed {seed} done")
runs = pd.DataFrame(rows)
runs.to_csv(RES / f"pairs_cv_runs{TAG}.csv", index=False)
M = ["accuracy", "precision", "recall", "F1", "AUC", "detection_at_5%FAR"]
summ = runs.groupby("model", sort=False)[M].agg(["mean", "std", "min", "max"])
summ.columns = [f"{m}_{s}" for m, s in summ.columns]
summ.to_csv(RES / f"pairs_cv_summary{TAG}.csv")

# ---------------------------------------------------------------- bootstrap over blocks, on the mean probability of all seeds
PM = {k: v / A.seeds for k, v in PSUM.items()}
short = {"L": "L-band (HH + HV + RFDI)", "C": "C-band (VV + VH + mRFDI)", "C+L": "C + L",
         "placebo": "placebo: L-band HH, before vs before"}
members = [np.array(ix) for ix in df.groupby("group").indices.values()]
rng = np.random.default_rng(0)
boot = {k: [] for k in short}
for _ in range(2000):
    i = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
    if y[i].min() == y[i].max():
        continue
    for k, name in short.items():
        boot[k].append(roc_auc_score(y[i], PM[name][i]))
B = pd.DataFrame(boot)
out = [{"quantity": f"AUC {k}", "value": roc_auc_score(y, PM[n]), "lo": B[k].quantile(.025), "hi": B[k].quantile(.975)}
       for k, n in short.items()]
for a, b in [("C", "L"), ("C+L", "C"), ("C+L", "L")]:
    d = B[a] - B[b]
    out.append({"quantity": f"AUC {a} - AUC {b}", "value": roc_auc_score(y, PM[short[a]]) - roc_auc_score(y, PM[short[b]]),
                "lo": d.quantile(.025), "hi": d.quantile(.975)})
out = pd.DataFrame(out)
out.to_csv(RES / f"pairs_cv_bootstrap{TAG}.csv", index=False)

print(f"\nPairs kept together, {A.seeds} seeds. Mean +- std over seeds:")
for name in models:
    r = runs[runs.model == name]
    print(f"  {name:38s}" + "  ".join(f"{m} {r[m].mean():.3f}+-{r[m].std():.3f}" for m in ["accuracy", "AUC", "detection_at_5%FAR"]))
print("\n95 % intervals, bootstrap over blocks (mean of all seeds):")
print(out.round(4).to_string(index=False))
print("\nSaved results/pairs_cv_runs.csv, pairs_cv_summary.csv, pairs_cv_bootstrap.csv, control_sources.csv")
