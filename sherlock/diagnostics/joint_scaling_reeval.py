"""Sherlock job behind two checks of 2026-12-17 (tasks, locks and takeover as adult_cv_selection.work):
  long    the infant cells of record for concept KL and surprisal put 22% and 7% of their expected looking past the 200
          simulated samples (the tail is integrated at the last simulated value). The 8 batches of the final stage of
          infant_cv_selection.py are repeated with the same seeds and 400 simulated samples (Exp. 1 and Exp. 2). With
          all 8 batches (2026-12-24) neither fit changes: concept KL CV R2 .450 -> .447 (its looking times do: 209 -> 172
          first-trial samples, .02% left past the horizon), surprisal .421 -> .422. The .42 -> .46 seen for concept KL in
          batches 1-2 alone was batch noise. The 400-sample runs are the record for all four variables.
  joint   the cells in the 10 best pairs under each constraint of joint_scaling_paper.py, re-evaluated like the
          shortlists: infants on 32 fresh rollouts of every sequence (seeds 7_900_000 + i), adults on 4 rollouts of every
          stimulus pair (8_100_000 + i).
summarize writes PHASE1/joint_scaling/reeval_{infants,adults}.csv (read by joint_scaling_paper.py) and long_sim_check.csv.
usage: joint_scaling_reeval.py OUT_DIR work|summarize [procs]"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adult_cv_selection as A                                      # noqa: E402
import infant_cv_selection as I                                     # noqa: E402
import joint_scaling_paper as J                                     # noqa: E402
from adult_seed_families import P1                                  # noqa: E402
from ranch import crossval, data, pipeline, selection               # noqa: E402
from ranch.linking import scaled_fit                                # noqa: E402
from ranch.settings import spec                                     # noqa: E402

LONG, T_LONG = ["kl_concept", "surprisal_b", "mi", "kl"], 400      # mi and kl (35% and 71% past 200 samples) added 2026-12-18
VT = data.VIOLATION_TYPES


def long_exp1(row, seed, procs):
    row = row.copy(); row["pooled_r2"] = row["pooled_rmse"] = float("nan")
    sel = selection.Selection("infants", row.kind, row.metric, "cv", row, True)
    selection.reevaluate_infant(sel, rollouts=32, seed=seed, procs=procs, T_max=T_LONG)
    q = sel.reevaluated
    return dict(kind=row.kind, T_max=T_LONG, curve=q["curve"], past_sim=q["past_sim"])


def long_exp2(row, seed, procs):
    pred = pipeline.exp2_infants(spec(row, row.kind), row.metric, float(row.world_EIGs), rollouts=16, seed=seed, procs=procs, T_max=T_LONG)
    return dict(kind=row.kind, T_max=T_LONG, curve=pred)


def tasks():
    W = I.winners(f"{P1}/cv_selection/infant_cv")
    t = [(f"long_{m}_{e}_f{k}", W[m], fn, base + 1000 * k + A.VARIABLES.index(m))                 # the final stage's seeds
         for k in range(1, 9) for e, fn, base in (("exp1", long_exp1, 9_500_000), ("exp2", long_exp2, 9_600_000)) for m in LONG]
    gi, ga = J.top_cells(P1)
    t += [(f"joint_infant_{n:02d}", r, I.exp1, 7_900_000 + n) for n, r in gi.iterrows()]
    t += [(f"joint_adult_{n:02d}", r, A.exp1, 8_100_000 + n) for n, r in ga.iterrows()]
    return t


def summarize(out):
    load = lambda pat: [json.load(open(f)) for f in sorted(glob.glob(f"{out}/results/{pat}.json"))]
    os.makedirs(f"{P1}/joint_scaling", exist_ok=True)
    for pop, extra in (("infant", ["kind", "past_sim"]), ("adult", [])):
        R = load(f"joint_{pop}_*")
        if R:
            pd.DataFrame([{**{k: r[k] for k in A.CELL + extra}, **r["curve"]} for r in R]).to_csv(f"{P1}/joint_scaling/reeval_{pop}s.csv", index=False)
        print(f"{len(R)} {pop} cells re-evaluated")
    cv = crossval.infants(reps=400); h2 = data.load_exp2_human_infants(); rows = []
    for m in LONG:
        for T, src, pat in ((200, f"{P1}/cv_selection/infant_cv", "final_{m}_{e}_f[1-8]"), (T_LONG, out, "long_{m}_{e}_f[1-8]")):
            r1 = [json.load(open(f)) for f in sorted(glob.glob(f"{src}/results/{pat.format(m=m, e='exp1')}.json"))]
            r2 = [json.load(open(f)) for f in sorted(glob.glob(f"{src}/results/{pat.format(m=m, e='exp2')}.json"))]
            rec = dict(metric=m, T_max=T, batches_exp1=len(r1), batches_exp2=len(r2))
            if r1:
                c = pd.DataFrame([q["curve"] for q in r1]).mean().to_frame().T; s = cv.score(crossval.curve_matrix(c, cv.conds))
                rec.update(past_sim=np.mean([q["past_sim"] for q in r1]), bg_1=c.bg_1[0], bg_10=c.bg_10[0], dev_10=c.dev_10[0], cv_rmse=s.rmse[0], cv_r2=s.r2[0])
            if r2:
                c2 = pd.DataFrame([q["curve"] for q in r2]).mean()
                rec.update(exp2_r=float(np.corrcoef([c2[v] for v in VT], [h2[v] for v in VT])[0, 1]), exp2_rmse=scaled_fit(c2.to_dict(), h2, VT)["rmse"],
                           **{f"exp2_{v}": c2[v] for v in VT})
            rows.append(rec)
    d = pd.DataFrame(rows); d.to_csv(f"{P1}/joint_scaling/long_sim_check.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(d.round(4).to_string(index=False))


if __name__ == "__main__":
    OUT, STAGE = sys.argv[1], sys.argv[2]
    PROCS = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    if STAGE == "work":
        A.work(OUT, tasks(), PROCS)
    elif STAGE == "list":
        print("\n".join(f"{n} seed {s}" for n, _, _, s in tasks()))
    else:
        summarize(OUT)
