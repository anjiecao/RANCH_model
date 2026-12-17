"""Comparisons behind the linking-variable claims (2026-12-17), from the curves `adult_cv_selection.py summarize` and
`infant_cv_selection.py summarize` write: baselines and ceiling under the same participant splits, and participant-bootstrap
intervals for differences in R2 between variables (the same resampled participants for every variable).
  Exp. 1  constant and linear baselines, the training part's own condition means as the prediction ("ceiling": an upper
          bound only where cells are well populated -- for the infants' sparse deviant cells it is noisier than any
          smooth curve and scores below the models), and bootstrap differences in squared correlation with the
          condition means.
  Exp. 2  infants: signed correlation over the five test types (a squared correlation hides a reversed order) and
          bootstrap differences, participants resampled within sample (Zoom, Lookit). Adults: participant-level Exp-2
          data are not among the pinned files, so only the Monte-Carlo spread over the 8 seed families is given.
usage: cv_comparisons.py CV_DIR   (holding adult_cv/ and infant_cv/)"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from adult_seed_families import EXP2_KEYS                           # noqa: E402
from ranch import crossval, data                                    # noqa: E402

VT = data.VIOLATION_TYPES
PAIRS = [("mi_concept", "surprisal_b"), ("mi_concept", "kl_concept"), ("surprisal_b", "kl_concept")]


def baselines(cv):
    c, h = [], []
    for ytr, yte in cv.splits():
        ok = np.isfinite(ytr) & np.isfinite(yte)
        c.append(np.sqrt(np.mean((yte[ok] - ytr[ok].mean()) ** 2)))
        h.append((np.sqrt(np.mean((yte[ok] - ytr[ok]) ** 2)), crossval.corr2(ytr[ok][None], yte[ok])[0]))
    return dict(constant_rmse=np.mean(c), ceiling_rmse=np.mean([a for a, _ in h]), ceiling_r2=np.mean([b for _, b in h]),
                **{f"linear_{k}": v for k, v in cv.score_linear().items()})


def exp1(cv, curves):
    X = crossval.curve_matrix(curves, cv.conds); m = list(curves.metric)
    B = cv.bootstrap_r2(X, n_boot=4000)
    print(pd.Series(baselines(cv)).round(3).to_string())
    for a, b in PAIRS:
        d = B[:, m.index(a)] - B[:, m.index(b)]
        print(f"  R2 {a} - {b}: {np.median(d):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]  P(>0) {np.mean(d > 0):.3f}")


def infant_exp2(curves, n_boot=4000, seed=1):
    z = pd.read_csv(f"{data.PAPER}/data/infants/exp2_zoom.csv", low_memory=False)
    l = pd.read_csv(f"{data.PAPER}/data/infants/exp2_lookit.csv", low_memory=False)
    parts = [z[(~z.exclude) & z.LT.notna()][["subject_num", "LT", "test_type"]],
             l[(~l.exclude) & l.LT.notna()][["subject_num", "LT", "violation_type"]].rename(columns={"violation_type": "test_type"})]
    mats = []
    for p in parts:                                              # subjects x test types: sums and counts
        s = p.pivot_table(index="subject_num", columns="test_type", values="LT", aggfunc="sum").reindex(columns=VT).fillna(0).values
        n = p.pivot_table(index="subject_num", columns="test_type", values="LT", aggfunc="count").reindex(columns=VT).fillna(0).values
        mats.append((s, n))
    X = curves[VT].values.astype(float); m = list(curves.metric)
    r = lambda y: np.array([np.corrcoef(x, y)[0, 1] for x in X])
    y0 = sum(s.sum(0) for s, _ in mats) / sum(n.sum(0) for _, n in mats)
    rng = np.random.default_rng(seed); R = np.empty((n_boot, len(X)))
    for i in range(n_boot):
        S = N = 0
        for s, n in mats:
            k = rng.integers(len(s), size=len(s)); S = S + s[k].sum(0); N = N + n[k].sum(0)
        R[i] = r(S / N)
    print(f"  participants: {[len(s) for s, _ in mats]}")
    for j, v in enumerate(m):
        print(f"  {v:12s} r {r(y0)[j]:+.3f} [{np.percentile(R[:, j], 2.5):+.3f}, {np.percentile(R[:, j], 97.5):+.3f}]")
    for a, b in PAIRS:
        d = R[:, m.index(a)] - R[:, m.index(b)]
        print(f"  r {a} - {b}: {np.median(d):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]  P(>0) {np.mean(d > 0):.3f}")


def adult_exp2(out):
    h = data.load_exp2_human_adults(); y = np.array([h[k] for k in EXP2_KEYS])
    for v in ("mi_concept", "kl_concept", "surprisal_b"):
        F = pd.DataFrame([json.load(open(f))["curve"] for f in sorted(glob.glob(f"{out}/results/family_{v}_exp2_f*.json"))])
        F = F[[f"{a}_{b}" for a, b in EXP2_KEYS]].values
        rs = np.array([np.corrcoef(x, y)[0, 1] for x in F]); half = [np.corrcoef(F[i::2].mean(0), y)[0, 1] ** 2 for i in (0, 1)]
        print(f"  {v:12s} r of the 8-family mean {np.corrcoef(F.mean(0), y)[0, 1]:+.3f}; R2 of each family {np.mean(rs ** 2):.3f} (sd {np.std(rs ** 2, ddof=1):.3f}); R2 of the two 4-family halves {half[0]:.3f} {half[1]:.3f}")


if __name__ == "__main__":
    D = sys.argv[1]
    print("ADULTS Exp. 1 (10-fold over participants, 75 conditions)"); exp1(crossval.adults(reps=100), pd.read_csv(f"{D}/adult_cv/adult_exp1_curves.csv"))
    print("ADULTS Exp. 2 (Monte-Carlo spread only)"); adult_exp2(f"{D}/adult_cv")
    print("INFANTS Exp. 1 (split halves of participants, 15 conditions)"); exp1(crossval.infants(reps=400), pd.read_csv(f"{D}/infant_cv/infant_exp1_curves.csv"))
    print("INFANTS Exp. 2 (five test types)"); infant_exp2(pd.read_csv(f"{D}/infant_cv/infant_exp2_curves.csv"))
