"""Toy example on synthetic data: the method step by step, on data where the truth is known.

Part 1 - one polygon. A 40 x 40 pixel forest patch (20 m pixels = 800 m x 800 m) is simulated twice:
  * "logging": 5 % of the pixels (small gaps of 1-4 pixels) lose 3 dB after logging;
  * "control": the same forest, no logging.
Both get the same seasonal drop of 0.5 dB, and speckle (gamma noise with 9 looks, as in NISAR GCOV).
Then the method of the paper is applied: B (before mean), A (after mean), 3x3 smoothing,
d = 10 log10(A / B), and the polygon features median(d), p10(d) and frac_drop = share of pixels with d < -1.5 dB.
Shows why the median hides selective logging while the tail and the fraction of dropping pixels see it.

Part 2 - a small synthetic data set: 30 logging polygons (2-8 % of pixels logged) and 30 controls; the
seasonal drop now varies between polygons (sd 0.2 dB), as it does in real forests.
AUC of each feature (0.5 = no separation) shows the same effect on many polygons.

Run:  python analysis/toy_example.py      (a few seconds, no real data needed)
Writes analysis/results/toy_example.png, analysis/results/toy_example.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from sklearn.metrics import roc_auc_score

RES = Path(__file__).resolve().parent / "results"
RES.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

N = 40                  # pixels per side (20 m pixels)
LOOKS = 9               # looks per pixel (speckle strength), as measured in NISAR GCOV
FOREST_DB = -10.0       # forest HV backscatter
SEASON_DB = -0.5        # mean seasonal drop, the same in logging and control
SEASON_SD = 0.2         # the seasonal drop varies from polygon to polygon (part 2), as in real forests
GAP_DB = -3.0           # drop in a logged pixel
THR_DB = 1.5            # threshold for a "strong" drop, as in the paper
N_BEF, N_AFT = 3, 3     # images before / after


def db(x):
    return 10 * np.log10(x)


def lin(x):
    return 10 ** (x / 10)


def gaps(frac):
    """Mask of logged pixels: small gaps of 1-4 pixels until `frac` of the patch is covered."""
    m = np.zeros((N, N), bool)
    while m.mean() < frac:
        r, c = rng.integers(0, N, 2)
        h, w = rng.integers(1, 3, 2)
        m[r:r + h, c:c + w] = True
    return m


def images(true_db, n):
    """n speckled images (power) of a true backscatter map (dB): gamma noise with mean 1."""
    return [lin(true_db) * rng.gamma(LOOKS, 1 / LOOKS, true_db.shape) for _ in range(n)]


def features(logged, season_sd=0.0):
    """Simulate one polygon and apply the method; returns the maps and the polygon features."""
    before_true = np.full((N, N), FOREST_DB)
    season = SEASON_DB + rng.normal(0, season_sd) if season_sd else SEASON_DB
    after_true = before_true + season + GAP_DB * logged
    B = uniform_filter(np.mean(images(before_true, N_BEF), axis=0), 3)    # eq. (1), before
    A = uniform_filter(np.mean(images(after_true, N_AFT), axis=0), 3)     # eq. (1), after
    d = db(A / B)                                                          # eq. (2)
    f = {"median_d": np.median(d), "p10_d": np.percentile(d, 10), "frac_drop": (d < -THR_DB).mean()}
    return after_true - before_true, d, f


# ---------------------------------------------------------------- part 1: one polygon, step by step
logged = gaps(0.05)
true_l, d_l, f_l = features(logged)
true_c, d_c, f_c = features(np.zeros((N, N), bool))
print("Part 1 - one polygon (40 x 40 pixels, 5 % logged, seasonal drop 0.5 dB, 9 looks)")
print(f"  logged pixels: {logged.sum()} of {N * N} ({logged.mean():.1%})")
print(f"  {'feature':10s} {'logging':>9s} {'control':>9s}")
for k in f_l:
    print(f"  {k:10s} {f_l[k]:9.3f} {f_c[k]:9.3f}")

# ---------------------------------------------------------------- part 2: small synthetic data set
rows = []
for i in range(30):
    rows.append({"poly": f"L{i:02d}", "label": 1, "logged_frac": (fr := rng.uniform(0.02, 0.08)), **features(gaps(fr), SEASON_SD)[2]})
    rows.append({"poly": f"C{i:02d}", "label": 0, "logged_frac": 0.0, **features(np.zeros((N, N), bool), SEASON_SD)[2]})
toy = pd.DataFrame(rows)
toy.to_csv(RES / "toy_example.csv", index=False)
auc = {k: roc_auc_score(toy.label, toy[k]) for k in ["median_d", "p10_d", "frac_drop"]}
print("\nPart 2 - 30 logging (2-8 % logged) vs 30 control polygons, seasonal drop varies (sd 0.2 dB); AUC (0.5 = no separation, <0.5 = lower in logging):")
for k, v in auc.items():
    print(f"  {k:10s} AUC {v:.3f}   (separation strength {abs(v - 0.5) * 2:.2f})")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 3, figsize=(14, 8.5))
kw = dict(cmap="RdBu", vmin=-4, vmax=4)
ax[0, 0].imshow(true_l, **kw); ax[0, 0].set_title("a) true change, logging polygon [dB]", loc="left", fontsize=10)
ax[0, 1].imshow(d_l, **kw); ax[0, 1].set_title("b) measured change d, logging [dB]", loc="left", fontsize=10)
im = ax[0, 2].imshow(d_c, **kw); ax[0, 2].set_title("c) measured change d, control [dB]", loc="left", fontsize=10)
fig.colorbar(im, ax=ax[0, :].tolist(), shrink=0.8, label="dB")
for a in ax[0]:
    a.set_xticks([]); a.set_yticks([])

bins = np.linspace(-5, 3, 60)
ax[1, 0].hist(d_c.ravel(), bins, alpha=0.6, color="#9a9a9a", label="control")
ax[1, 0].hist(d_l.ravel(), bins, alpha=0.6, color="#d1495b", label="logging")
ax[1, 0].axvline(-THR_DB, ls="--", c="k", lw=1); ax[1, 0].text(-THR_DB - 0.1, ax[1, 0].get_ylim()[1] * 0.9, "−1.5 dB", ha="right", fontsize=9)
ax[1, 0].set_title("d) distribution of d over the pixels", loc="left", fontsize=10)
ax[1, 0].set_xlabel("d [dB]"); ax[1, 0].set_ylabel("pixels"); ax[1, 0].legend(frameon=False)

names = ["median_d", "p10_d", "frac_drop"]
x = np.arange(3)
db_feats = ["median_d", "p10_d"]                                      # left axis, dB
ax[1, 1].bar(x[:2] - 0.2, [f_c[k] for k in db_feats], 0.4, color="#9a9a9a", label="control")
ax[1, 1].bar(x[:2] + 0.2, [f_l[k] for k in db_feats], 0.4, color="#d1495b", label="logging")
ax[1, 1].axhline(0, c="k", lw=0.8); ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(names)
ax[1, 1].set_ylabel("dB")
ax2 = ax[1, 1].twinx()                                               # right axis, fraction of pixels
ax2.bar(x[2] - 0.2, f_c["frac_drop"], 0.4, color="#9a9a9a", hatch="//", edgecolor="w")
ax2.bar(x[2] + 0.2, f_l["frac_drop"], 0.4, color="#d1495b", hatch="//", edgecolor="w")
ax2.set_ylabel("frac_drop (hatched, right axis)"); ax2.set_ylim(0, max(f_l["frac_drop"], f_c["frac_drop"]) * 1.3)
ax2.spines[["top"]].set_visible(False)
ax[1, 1].axvline(1.5, c="grey", lw=0.6, ls=":")
ax[1, 1].set_title("e) polygon features", loc="left", fontsize=10)
ax[1, 1].legend(frameon=False, loc="lower left")

ax[1, 2].bar(x, [abs(auc[k] - 0.5) * 2 for k in names], color="#1f3864")
for i, k in enumerate(names):
    ax[1, 2].text(i, abs(auc[k] - 0.5) * 2 + 0.02, f"AUC {auc[k]:.2f}", ha="center", fontsize=9)
ax[1, 2].set_xticks(x); ax[1, 2].set_xticklabels(names); ax[1, 2].set_ylim(0, 1.1)
ax[1, 2].set_ylabel("separation |2·AUC − 1|")
ax[1, 2].set_title("f) 30 logging vs 30 control polygons", loc="left", fontsize=10)
for a in (ax[1, 0], ax[1, 2]):
    a.spines[["top", "right"]].set_visible(False)
ax[1, 1].spines[["top"]].set_visible(False)
fig.savefig(RES / "toy_example.png", dpi=150, bbox_inches="tight")
print("\nSaved results/toy_example.png, results/toy_example.csv")
