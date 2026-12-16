"""B3: balanced L-band vs C-band comparison - is C-band better only because it has more images?

L-band HV has 4 dates (1 before, up to 3 after); Sentinel-1 has VV + VH on all 12 dates. Here C-band is
recomputed on only 4 dates (features_s1_4dates.csv: the Sentinel-1 images 6 days after the 4 HV dates) and
compared with L-band on the same polygons, the same features, the same validation as pairs_cv.py
(each control in the same fold as its source polygon, 10 seeds, bootstrap over blocks).

Models:
  L  HV only           - cross-pol L-band, 4 dates
  L  HH + HV + RFDI    - full L-band (reference)
  C  VH only, 4 dates  - cross-pol C-band, same number of images as L HV  -> fairest pair with "L HV only"
  C  full, 4 dates     - VV + VH + mRFDI on 4 dates
  C  full, 12 dates    - the main C-band model
  C 4 dates + L        - combination with balanced C-band

Run (after pixel_features_s1.py with --dates ... --out features_s1_4dates.csv):
    cd analysis && python b3_balanced.py "../deter_brasilia_dataset/deter-amz-deter-public.shp"
Writes analysis/results/b3_runs.csv, b3_summary.csv, b3_bootstrap.csv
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
ap = argparse.ArgumentParser()
ap.add_argument("shp", help="DETER shapefile (to find the source polygon of every control)")
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--block-km", type=float, default=10, help="size of the spatial blocks")
A = ap.parse_args()
BLOCK = A.block_km * 1000
TAG = "" if A.block_km == 10 else f"_b{A.block_km:g}"     # suffix of the output files

CHANGE = ("_diff", "_diff_p10", "_diff_p90", "_diff_std", "_frac_drop", "_frac_rise")

# ---------------------------------------------------------------- data: L-band, C-band 12 dates, C-band 4 dates
df = pd.read_csv(HERE / "features_nisar.csv", parse_dates=["view_date"])
drop = ["label", "view_date", "n_pixels"]
s12 = pd.read_csv(HERE / "features_s1.csv").drop(columns=drop, errors="ignore")
s4 = pd.read_csv(HERE / "features_s1_4dates.csv").drop(columns=drop, errors="ignore")
s4 = s4.rename(columns={c: "C4_" + c for c in s4.columns if c != "poly_id"})
df = df.merge(s12, on="poly_id").merge(s4, on="poly_id")
df = df[(df.forest_frac >= 0.9) & (df.view_date >= "2026-08-01")].reset_index(drop=True)
y = df.label.values

# ---------------------------------------------------------------- groups: 10 km block of the source polygon (as pairs_cv.py)
logging, controls = load_polygons(A.shp)
source = dict(zip(controls.poly_id, controls.source))
df["source"] = [pid if pid.startswith("P") else source.get(pid) for pid in df.poly_id]
cen = logging.to_crs(32722).geometry.centroid
src_xy = dict(zip(logging.poly_id, zip(cen.x, cen.y)))
df["group"] = [f"{int(src_xy[s][0] // BLOCK)}_{int(src_xy[s][1] // BLOCK)}" for s in df.source]
folds = list(GroupKFold(5).split(df, y, groups=df.group))
print(f"{int(y.sum())} logging, {int((y == 0).sum())} control, {df.group.nunique()} blocks")
print("C-band 4 dates: images before", sorted(df.C4_S1_n_bef.unique()), "after", sorted(df.C4_S1_n_aft.unique()))
print("L-band HV:      images before", sorted(df.HV_n_bef.dropna().unique()), "after", sorted(df.HV_n_aft.dropna().unique()))


def pick(prefixes, pre=""):
    """Change columns whose name starts with one of the prefixes (e.g. 'HV_', 'VVcov_', 'mRFDI_')."""
    out = []
    for c in df.columns:
        name = c[len(pre):] if pre and c.startswith(pre) else (None if pre else c)
        if name and name.endswith(CHANGE) and any(name.startswith(p) for p in prefixes) and df[c].notna().mean() > 0.9:
            out.append(c)
    return out


L_HV = pick(["HV_"])
L_FULL = pick(["HH_", "HV_", "HHcov_", "HVcov_", "RFDI_"])
C4_VH = pick(["VH_"], "C4_")
C4_FULL = pick(["VV_", "VH_", "VVcov_", "VHcov_", "mRFDI_"], "C4_")
C12_FULL = [c for c in pick(["VV_", "VH_", "VVcov_", "VHcov_", "mRFDI_"]) if not c.startswith("C4_")]
models = {"L HV only": L_HV, "L HH + HV + RFDI": L_FULL, "C VH only, 4 dates": C4_VH,
          "C full, 4 dates": C4_FULL, "C full, 12 dates": C12_FULL, "C 4 dates + L": C4_FULL + L_FULL}
for k, v in models.items():
    print(f"  {k:20s} {len(v):2d} features")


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
    thr = np.quantile(p[y == 0], 0.95)
    return {"accuracy": (tp + tn) / len(y), "F1": 2 * tp / max(2 * tp + fp + fn, 1), "AUC": roc_auc_score(y, p),
            "detection_at_5%FAR": (p[y == 1] > thr).mean()}


rows, PSUM = [], {}
for seed in range(A.seeds):
    for name, c in models.items():
        p = oof(c, seed)
        PSUM[name] = PSUM.get(name, 0) + p
        rows.append({"seed": seed, "model": name, "n_features": len(c), **metrics(p)})
    print(f"seed {seed} done")
runs = pd.DataFrame(rows)
runs.to_csv(RES / f"b3_runs{TAG}.csv", index=False)
M = ["accuracy", "F1", "AUC", "detection_at_5%FAR"]
summ = runs.groupby("model", sort=False)[M].agg(["mean", "std"])
summ.columns = [f"{m}_{s}" for m, s in summ.columns]
summ.to_csv(RES / f"b3_summary{TAG}.csv")

# ---------------------------------------------------------------- bootstrap over blocks, on the mean probability of all seeds
PM = {k: v / A.seeds for k, v in PSUM.items()}
pairs = [("C VH only, 4 dates", "L HV only"), ("C full, 4 dates", "L HH + HV + RFDI"),
         ("C full, 12 dates", "C full, 4 dates"), ("C 4 dates + L", "L HH + HV + RFDI")]
members = [np.array(ix) for ix in df.groupby("group").indices.values()]
rng = np.random.default_rng(0)
boot = {k: [] for k in models}
for _ in range(2000):
    i = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
    if y[i].min() == y[i].max():
        continue
    for k in models:
        boot[k].append(roc_auc_score(y[i], PM[k][i]))
B = pd.DataFrame(boot)
out = [{"quantity": f"AUC {k}", "value": roc_auc_score(y, PM[k]), "lo": B[k].quantile(.025), "hi": B[k].quantile(.975)}
       for k in models]
for a, b in pairs:
    d = B[a] - B[b]
    out.append({"quantity": f"AUC [{a}] - [{b}]", "value": roc_auc_score(y, PM[a]) - roc_auc_score(y, PM[b]),
                "lo": d.quantile(.025), "hi": d.quantile(.975)})
out = pd.DataFrame(out)
out.to_csv(RES / f"b3_bootstrap{TAG}.csv", index=False)

print(f"\nB3, pairs kept together, {A.seeds} seeds. Mean +- std over seeds:")
for name in models:
    r = runs[runs.model == name]
    print(f"  {name:20s}" + "  ".join(f"{m} {r[m].mean():.3f}+-{r[m].std():.3f}" for m in ["accuracy", "AUC", "detection_at_5%FAR"]))
print("\n95 % intervals, bootstrap over blocks (mean of all seeds):")
print(out.round(4).to_string(index=False))
print("\nSaved results/b3_runs.csv, b3_summary.csv, b3_bootstrap.csv")
