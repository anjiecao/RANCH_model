"""Joint scaling with the paper's statistic (2026-12-17; supersedes joint_scaling.py, which fitted an intercept and used
21 adult cells). RANCH_analysis helper/joint_scaling.R: for every (infant cell, adult cell) pair one regression through
the origin, LT (s) = b * samples, over the infants' 15 condition means and the adults' 75 (trial type x trial x block
length) at once; the pair of record minimises the pooled RMSE, so the parameters, not the scaling, have to absorb the
populations' difference in looking time.
Concept-EIG grids of record: granch_fast/phase1/infant_curves.csv.gz (200 samples, no cap; lesion cells excluded) and
adult_preds_selfcons_ext.csv. Both are Monte-Carlo estimates (infants 8 rollouts per sequence, adults 96 trajectories),
so the grid only ranks; `precise` repeats the analysis on the re-evaluated curves of the cells in the 10 best pairs under
each constraint (joint_scaling_reeval.py: infants 32 rollouts per sequence, adults 4 rollouts of every pair).
  1. best pair overall and under constraints on which parameters may differ between the populations;
  2. sensitivity (v2 Figure 11): each cell's best joint RMSE over the other population's cells, by parameter value;
  3. the same with an intercept, to show what the choice of statistic does.
usage: joint_scaling_paper.py PHASE1_DIR OUT_DIR"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from ranch import crossval                                          # noqa: E402

M = "mi_concept"
PAR = ["V_prior", "alpha_prior", "beta_prior", "sd_epsilon", "sigma_true"]
CONSTRAINTS = {"everything shared but w": PAR, "sigma_true free": ["V_prior", "alpha_prior", "beta_prior", "sd_epsilon"],
               "sd_eps free": ["V_prior", "alpha_prior", "beta_prior", "sigma_true"], "sd_eps and sigma_true free": ["V_prior", "alpha_prior", "beta_prior"],
               "prior free, noise shared": ["sd_epsilon", "sigma_true"], "all free": []}


def pair_fits(Xi, yi, Xa, ya, intercept=False):
    """(Ni, Na) pooled RMSE and slope (and intercept) of LT = [a +] b * samples for every pair, from per-cell sums."""
    n = Xi.shape[1] + Xa.shape[1]
    Sx = Xi.sum(1)[:, None] + Xa.sum(1)[None, :]
    Sxx = (Xi ** 2).sum(1)[:, None] + (Xa ** 2).sum(1)[None, :]
    Sxy = (Xi @ yi)[:, None] + (Xa @ ya)[None, :]
    Sy, Syy = yi.sum() + ya.sum(), (yi ** 2).sum() + (ya ** 2).sum()
    if intercept:
        b = (n * Sxy - Sx * Sy) / (n * Sxx - Sx ** 2); a = (Sy - b * Sx) / n
    else:
        b = Sxy / Sxx; a = np.zeros_like(b)
    sse = Syy - 2 * a * Sy - 2 * b * Sxy + n * a ** 2 + 2 * a * b * Sx + b ** 2 * Sxx
    return np.sqrt(np.maximum(sse, 0) / n), a, b


def best_under(R, ci, ca, shared):
    ok = np.ones_like(R, dtype=bool)
    for k in shared:
        ok &= np.isclose(ci[k].values[:, None], ca[k].values[None, :])
    if not ok.any():
        return None
    Rm = np.where(ok, R, np.inf)
    return np.unravel_index(np.argmin(Rm), R.shape)


def describe(ci, ca, i, j):
    fi, fa = ci.iloc[i], ca.iloc[j]
    return " | ".join(f"{k.split('_')[0]} {fi[k]:g}/{fa[k]:g}" for k in PAR) + f" | w {fi.world_EIGs:.1e}/{fa.world_EIGs:.1e}"


def analyse(name, Xi, ci, yi, Xa, ca, ya, out):
    ni, na = len(yi), len(ya)
    part = lambda x, y, b: float(np.sqrt(np.mean((y - b * x) ** 2)))
    rows = []
    for stat, icpt in (("through the origin (paper)", False), ("with intercept", True)):
        R, A, B = pair_fits(Xi, yi, Xa, ya, icpt)
        print(f"\n{name}, {stat}: {len(ci)} infant x {len(ca)} adult cells; joint RMSE min {R.min():.3f} s, median {np.median(R):.3f} s")
        for con, shared in CONSTRAINTS.items():
            ij = best_under(R, ci, ca, shared)
            if ij is None:
                continue
            i, j = ij
            rows.append(dict(set=name, statistic=stat, constraint=con, joint_rmse=R[i, j], a=A[i, j], b=B[i, j],
                             rmse_infants=float(np.sqrt(np.mean((yi - A[i, j] - B[i, j] * Xi[i]) ** 2))),
                             rmse_adults=float(np.sqrt(np.mean((ya - A[i, j] - B[i, j] * Xa[j]) ** 2))),
                             r2_infants=float(np.corrcoef(Xi[i], yi)[0, 1] ** 2), r2_adults=float(np.corrcoef(Xa[j], ya)[0, 1] ** 2),
                             infant_first=Xi[i][0], adult_first=Xa[j][0], params_infant_adult=describe(ci, ca, i, j)))
        if not icpt:
            sens = []
            for pop, cells, axis in (("infants", ci, 1), ("adults", ca, 0)):
                best = R.min(axis=axis)
                for k in PAR:
                    for v, grp in pd.Series(best).groupby(cells[k].values):
                        sens.append(dict(set=name, population=pop, parameter=k, value=v, best=grp.min(), p10=grp.quantile(.1), median=grp.median(), n_cells=len(grp)))
            sens = pd.DataFrame(sens); sens.to_csv(f"{out}/joint_scaling_sensitivity_{name}.csv", index=False)
            pd.DataFrame(dict(p_i=np.repeat(np.arange(len(ci)), len(ca)), p_a=np.tile(np.arange(len(ca)), len(ci)), rmse=R.ravel().round(4))
                         ).to_csv(f"{out}/joint_scaling_fits_{name}.csv.gz", index=False)       # every pair, for the histograms of v2 Figure 11
            ci.to_csv(f"{out}/joint_scaling_infant_cells_{name}.csv", index_label="p_i"); ca.to_csv(f"{out}/joint_scaling_adult_cells_{name}.csv", index_label="p_a")
    con = pd.DataFrame(rows)
    print(con.drop(columns=["set"]).round(3).to_string(index=False))
    print("\nSENSITIVITY (through the origin): each cell's best joint RMSE, by parameter value\n" + sens.drop(columns=["set"]).round(3).to_string(index=False))
    return con


def grids(P1):
    """Infant and adult concept-EIG grid cells of record with their condition matrices and the human condition means."""
    cvi, cva = crossval.infants(reps=1), crossval.adults(reps=1)
    gi = pd.read_csv(f"{P1}/infant_curves.csv.gz"); gi = gi[(gi.metric == M) & (gi.kind != "lesion_infants")].reset_index(drop=True)
    ga = pd.read_csv(f"{P1}/adult_preds_selfcons_ext.csv"); ga = ga[ga.metric == M].reset_index(drop=True)
    return cvi, cva, gi, ga


def top_cells(P1, n=10):
    """Grid cells in the n best pairs (through the origin) under any constraint: the cells worth re-evaluating."""
    cvi, cva, gi, ga = grids(P1)
    R, _, _ = pair_fits(crossval.curve_matrix(gi, cvi.conds), cvi.means, crossval.curve_matrix(ga, cva.conds), cva.means)
    I, J = set(), set()
    for shared in CONSTRAINTS.values():
        ok = np.ones_like(R, dtype=bool)
        for k in shared:
            ok &= np.isclose(gi[k].values[:, None], ga[k].values[None, :])
        flat = np.argsort(np.where(ok, R, np.inf), axis=None)[:n]
        i, j = np.unravel_index(flat, R.shape); I |= set(i.tolist()); J |= set(j.tolist())
    return gi.iloc[sorted(I)].reset_index(drop=True), ga.iloc[sorted(J)].reset_index(drop=True)


if __name__ == "__main__":
    P1, OUT = sys.argv[1], sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 120)
    cvi, cva, gi, ga = grids(P1)
    yi, ya = cvi.means, cva.means
    keep = PAR + ["world_EIGs"]
    res = [analyse("grid", crossval.curve_matrix(gi, cvi.conds), gi[keep + ["kind"]], yi, crossval.curve_matrix(ga, cva.conds), ga[keep], ya, OUT)]
    if os.path.exists(f"{P1}/joint_scaling/reeval_infants.csv"):       # written by joint_scaling_reeval.py summarize
        si, sa = pd.read_csv(f"{P1}/joint_scaling/reeval_infants.csv"), pd.read_csv(f"{P1}/joint_scaling/reeval_adults.csv")
        res.append(analyse("precise", crossval.curve_matrix(si, cvi.conds), si[keep + ["kind"]], yi, crossval.curve_matrix(sa, cva.conds), sa[keep], ya, OUT))
    pd.concat(res).to_csv(f"{OUT}/joint_scaling_constraints.csv", index=False)
