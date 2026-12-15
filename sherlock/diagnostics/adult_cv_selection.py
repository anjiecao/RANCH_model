"""The adult cells of record under the statistic the paper describes (2026-12-15): selection by 10-fold cross-validation
over participants (ranch.crossval.adults), and noise-averaged curves behind every reported adult number.
  shortlist  the record's grid ranked by 10-fold CV RMSE; the 10 best sign-consistent, non-saturated cells per variable
             that the September shortlist (ranked on 21 condition means) did not re-evaluate are re-evaluated like it
             (every pair x 4 rollouts, seeds 7_700_000 + i).
  families   per variable the best re-evaluated cell by 10-fold CV RMSE, on 8 fresh seed families: Exp. 1 (every pair x 4,
             seeds 9_300_000 + 1000 k + i) and Exp. 2 (every pair x 12, 9_400_000 + 1000 k + i), with full curves stored.
             Scores are computed on the curve averaged over families: averaging each family's R2 instead attenuates the
             noisier variables more (surprisal's R2 reads .60 that way and .64 on the average curve; EIG's .62 and .62).
Tasks, locks and takeover as adult_seed_families.py, so workers on several nodes share the list.
usage: adult_cv_selection.py OUT_DIR shortlist|families|summarize [procs]"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from adult_seed_families import EXP2_KEYS, P1, claim, log           # noqa: E402
from ranch import crossval, data, pipeline, selection               # noqa: E402
from ranch.linking import scaled_fit                                # noqa: E402
from ranch.settings import spec                                     # noqa: E402

VARIABLES = ["mi_concept", "kl_concept", "surprisal_b", "eig_code", "mi", "kl"]
CELL = ["metric", "setting", "world_EIGs", "V_prior", "alpha_prior", "beta_prior", "sd_epsilon", "sigma_true"]
CURVE = [f"bg_{t}" for t in range(1, 12)] + [f"dev_{d}" for d in range(1, 11)]
K_FAMILIES = 8


def cell_key(d):
    return list(zip(d.metric, d.setting.astype(int), np.round(np.log10(d.world_EIGs.astype(float)), 3)))


def to_add():
    """Grid cells in the CV top 10 of their variable that the September shortlist lacks, best ranks first."""
    cv = crossval.adults()
    g = pd.read_csv(f"{P1}/adult_preds_selfcons_ext.csv")
    X = crossval.curve_matrix(g, cv.conds)
    g["cv_rmse_grid"] = cv.score(X).rmse
    g["sign"] = (X - X.mean(1, keepdims=True)) @ (cv.means - cv.means.mean())
    have = set(cell_key(pd.read_csv(f"{P1}/adult_shortlist.csv")))
    out = []
    for m in VARIABLES:
        h = g[(g.metric == m) & (g.sign > 0) & (g.bg_1 < 76)].sort_values("cv_rmse_grid").head(10).reset_index(drop=True)
        h["rank"] = h.index + 1
        out.append(h[[k not in have for k in cell_key(h)]])
    return pd.concat(out).reset_index(drop=True)


def reevaluated(out):
    """September shortlist + the added cells, scored by 10-fold CV on their re-evaluated curves."""
    cv = crossval.adults(reps=100)
    d = [pd.read_csv(f"{P1}/adult_shortlist.csv")[CELL + CURVE].assign(source="september")]
    R = [json.load(open(f)) for f in sorted(glob.glob(f"{out}/results/shortlist_*.json"))]
    if R:
        d.append(pd.DataFrame([{**{k: r[k] for k in CELL}, **r["curve"], "source": "added"} for r in R]))
    d = pd.concat(d, ignore_index=True)
    s = cv.score(crossval.curve_matrix(d, cv.conds))
    return d.assign(cv_rmse=s.rmse, cv_r2=s.r2)


def winners(out):
    d = reevaluated(out)
    return {m: d[d.metric == m].sort_values("cv_rmse").iloc[0] for m in VARIABLES}


def exp1(row, seed, procs):
    row = row.copy(); row["r2_21"], row["rmse21_cv"] = np.nan, np.nan       # the grid scores Selection carries: unused here
    sel = selection.Selection("adults", "adult_ext", row.metric, "cv", row, True)
    selection.reevaluate_adult(sel, seed=seed, procs=procs)
    return dict(curve=sel.reevaluated["curve"], curve_se=sel.reevaluated["curve_se"])


def exp2(row, seed, procs):
    fam, dev, draws = pipeline.exp2_adults(spec(row, "adult_ext"), row.metric, float(row.world_EIGs), "stochastic",
                                           rollouts=pipeline.ROLLOUTS["exp2_adults"], seed=seed, procs=procs, mc=True)
    se = pipeline.mc_fit(pipeline.exp2_adult_units(draws), data.load_exp2_human_adults(), EXP2_KEYS, n_boot=2)["se_stim"]
    pred = {**fam, **dev}
    return dict(curve={f"{a}_{b}": pred[(a, b)] for a, b in EXP2_KEYS}, curve_se={f"{a}_{b}": se[(a, b)] for a, b in EXP2_KEYS})


def work(out, tasks, procs):
    """tasks: (name, row, function, seed)."""
    os.makedirs(f"{out}/results", exist_ok=True); os.makedirs(f"{out}/locks", exist_ok=True)
    log(f"{len(tasks)} tasks")
    for _ in range(2):
        for name, row, fn, seed in tasks:
            fo = f"{out}/results/{name}.json"
            if os.path.exists(fo) or not claim(out, name):
                continue
            t0 = time.time()
            res = dict(task=name, seed=seed, **{k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in CELL}, **fn(row, seed, procs))
            res["seconds"] = time.time() - t0
            with open(f"{out}/results/.{name}.tmp", "w") as f:
                json.dump(res, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            os.replace(f"{out}/results/.{name}.tmp", fo)
            log(f"done {name} in {res['seconds'] / 60:.1f} min")
    log("nothing left for this worker")                      # the next stage depends (afterok) on every worker of this one


def summarize(out):
    cv = crossval.adults(reps=100)
    h2 = data.load_exp2_human_adults()
    rows, c1, c2 = [], [], []
    for m, r in winners(out).items():
        fams = {e: [json.load(open(f)) for f in sorted(glob.glob(f"{out}/results/family_{m}_{e}_f*.json"))] for e in ("exp1", "exp2")}
        rec = {k: r[k] for k in CELL}
        if fams["exp1"]:
            d = pd.DataFrame([q["curve"] for q in fams["exp1"]]); mean = d.mean().to_frame().T
            X = crossval.curve_matrix(pd.concat([mean, d]), cv.conds); s = cv.score(X)
            rec.update(families=len(d), cv_rmse=s.rmse[0], cv_r2=s.r2[0], cv_r2_family_sd=s.r2[1:].std(ddof=1), r2_75=crossval.corr2(X[:1], cv.means)[0])
            c1.append({**{k: r[k] for k in CELL}, **mean.iloc[0].to_dict()})
        if fams["exp2"]:
            d = pd.DataFrame([q["curve"] for q in fams["exp2"]]); pred = {k: float(d[f"{k[0]}_{k[1]}"].mean()) for k in EXP2_KEYS}
            f = scaled_fit(pred, h2, EXP2_KEYS); rec.update(exp2_r2=f["r2"], exp2_rmse=f["rmse"] / 1000)
            c2.append({**{k: r[k] for k in CELL}, **d.mean().to_dict()})
        rows.append(rec)
    for n, d in (("adult_cv_summary", rows), ("adult_exp1_curves", c1), ("adult_exp2_curves", c2)):
        pd.DataFrame(d).to_csv(f"{out}/{n}.csv", index=False)
    reevaluated(out).to_csv(f"{out}/adult_shortlist_cv.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    OUT, STAGE = sys.argv[1], sys.argv[2]
    PROCS = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    if STAGE == "shortlist":
        work(OUT, [(f"shortlist_{i:02d}_{r.metric}", r, exp1, 7_700_000 + i) for i, r in to_add().iterrows()], PROCS)
    elif STAGE == "families":
        W = winners(OUT)
        work(OUT, [(f"family_{m}_{e}_f{k}", W[m], fn, base + 1000 * k + VARIABLES.index(m)) for k in range(1, K_FAMILIES + 1)
                   for e, fn, base in (("exp1", exp1, 9_300_000), ("exp2", exp2, 9_400_000)) for m in VARIABLES], PROCS)
    else:
        summarize(OUT)
