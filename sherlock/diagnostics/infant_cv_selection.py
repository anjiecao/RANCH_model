"""The infant cells of record under the paper's statistic (2026-12-15), with the adults' two-stage protocol: the grid
(8 rollouts per stimulus sequence) only shortlists, because its best scores are optimistic (surprisal's best cell reads
R2 .50 on the grid and .35 on fresh seeds).
  shortlist  granch_fast/phase1/infant_curves.csv.gz (every selfcons cell, 200 samples, no cap) ranked by split-half CV
             RMSE over participants (ranch.crossval.infants); the 10 best sign-consistent, non-collapsed cells per
             variable re-evaluated on 32 fresh rollouts of every sequence (seeds 7_500_000 + i).
  final      the best of them per variable: Exp. 1 on 8 x 32 fresh rollouts (seeds 9_500_000 + 1000 k + i) and Exp. 2 on
             8 x 16 (9_600_000 + 1000 k + i), curves stored and averaged over the 8 batches before scoring.
usage: infant_cv_selection.py OUT_DIR shortlist|final|summarize [procs]"""
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from adult_cv_selection import CELL, VARIABLES, work                # noqa: E402
from adult_seed_families import P1                                  # noqa: E402
from ranch import crossval, data, pipeline, selection               # noqa: E402
from ranch.linking import scaled_fit                                # noqa: E402
from ranch.settings import spec                                     # noqa: E402

VT = data.VIOLATION_TYPES


def grid_top(n=10):
    cv = crossval.infants()
    g = pd.read_csv(f"{P1}/infant_curves.csv.gz"); g = g[g.kind != "lesion_infants"].reset_index(drop=True)
    X = crossval.curve_matrix(g, cv.conds)
    g["cv_rmse_grid"] = cv.score(X).rmse
    g["sign"] = (X - X.mean(1, keepdims=True)) @ (cv.means - cv.means.mean())
    ok = g[(g.sign > 0) & (g.bg_10 > 1.02)]
    return pd.concat([ok[ok.metric == m].sort_values("cv_rmse_grid").head(n) for m in VARIABLES]).reset_index(drop=True)


def exp1(row, seed, procs):
    row = row.copy(); row["pooled_r2"] = row["pooled_rmse"] = float("nan")      # grid scores Selection carries: unused here
    sel = selection.Selection("infants", row.kind, row.metric, "cv", row, True)
    selection.reevaluate_infant(sel, rollouts=32, seed=seed, procs=procs)
    q = sel.reevaluated
    return dict(kind=row.kind, curve=q["curve"], curve_se=q["curve_se"], past_sim=q["past_sim"])


def exp2(row, seed, procs):
    pred, draws = pipeline.exp2_infants(spec(row, row.kind), row.metric, float(row.world_EIGs), rollouts=16, seed=seed, procs=procs, mc=True)
    se = {vt: pd.Series([u.mean() for u in draws[vt]]).sem() for vt in VT}
    return dict(kind=row.kind, curve=pred, curve_se=se)


def load(out, pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{out}/results/{pattern}.json"))]


def reevaluated(out):
    cv = crossval.infants(reps=400)
    d = pd.DataFrame([{**{k: r[k] for k in CELL + ["kind"]}, **r["curve"], "past_sim": r["past_sim"]} for r in load(out, "shortlist_*")])
    s = cv.score(crossval.curve_matrix(d, cv.conds))
    return d.assign(cv_rmse=s.rmse, cv_r2=s.r2)


def winners(out):
    d = reevaluated(out)
    return {m: d[d.metric == m].sort_values("cv_rmse").iloc[0] for m in VARIABLES if (d.metric == m).any()}


def summarize(out):
    cv = crossval.infants(reps=400); h2 = data.load_exp2_human_infants()
    rows, c1, c2 = [], [], []
    for m, r in winners(out).items():
        rec = {k: r[k] for k in CELL}
        a, b = load(out, f"final_{m}_exp1_f*"), load(out, f"final_{m}_exp2_f*")
        if a:
            d = pd.DataFrame([q["curve"] for q in a]); mean = d.mean().to_frame().T
            X = crossval.curve_matrix(pd.concat([mean, d]), cv.conds); s = cv.score(X)
            rec.update(batches=len(d), cv_rmse=s.rmse[0], cv_r2=s.r2[0], cv_r2_batch_sd=s.r2[1:].std(ddof=1), r2_15=crossval.corr2(X[:1], cv.means)[0],
                       past_sim=pd.Series([q["past_sim"] for q in a]).mean())
            c1.append({**{k: r[k] for k in CELL}, **mean.iloc[0].to_dict()})
        if b:
            d = pd.DataFrame([q["curve"] for q in b]); f = scaled_fit(d.mean().to_dict(), h2, VT)
            rec.update(exp2_r2=f["r2"], exp2_rmse=f["rmse"], exp2_order=">".join(v[:4] for v in d.mean().sort_values(ascending=False).index))
            c2.append({**{k: r[k] for k in CELL}, **d.mean().to_dict()})
        rows.append(rec)
    for n, d in (("infant_cv_summary", rows), ("infant_exp1_curves", c1), ("infant_exp2_curves", c2)):
        pd.DataFrame(d).to_csv(f"{out}/{n}.csv", index=False)
    reevaluated(out).to_csv(f"{out}/infant_shortlist_cv.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    OUT, STAGE = sys.argv[1], sys.argv[2]
    PROCS = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    if STAGE == "shortlist":
        work(OUT, [(f"shortlist_{i:02d}_{r.metric}", r, exp1, 7_500_000 + i) for i, r in grid_top().iterrows()], PROCS)
    elif STAGE == "final":
        W = winners(OUT)
        work(OUT, [(f"final_{m}_{e}_f{k}", W[m], fn, base + 1000 * k + VARIABLES.index(m)) for k in range(1, 9)
                   for e, fn, base in (("exp1", exp1, 9_500_000), ("exp2", exp2, 9_600_000)) for m in W], PROCS)
    else:
        summarize(OUT)
