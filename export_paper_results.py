"""Everything the manuscript reads from the model, written from the record (2026-12-18, updated 2026-12-24; script
written with Claude Fable 5.2 and Opus 5.6). Run it again whenever the record changes; nothing it writes is edited by hand.

usage: export_paper_results.py PAPER_DIR      (a checkout of pkbb_paper_writing; human data are read from data.PAPER)

Everything goes under PAPER_DIR/data/model_results/, in the formats of the v2 files the manuscript's chunks read, so the
chunks only change the paths they read. The v2 model outputs stay where they are (data/infants/crossvalidation, ...):
they are the published record, and this repository's tests reproduce the published values from them.
  table1.csv, results.json, comparisons.txt, joint_scaling_constraints.csv, README.md
  crossvalidation/infant_resnet50_{EIG,KL,surprisal_short,nonoise,nolearning}_CV.csv   one row per grid cell
  crossvalidation/adult_kfold_resnet50_{eig,kl,surprisal,nonoise,nolearning}.csv       one row per grid cell (RMSE in ms)
  plots/exp1_{infant,adult}_sim_plot.csv, plots/exp2_{infant,adult}_plot.csv           figure data
  generalization/{infant,adult}_generalization.csv                                     Experiment 2, concept EIG, native samples
  joint_scaling_fits.csv.gz, param_info.csv

What the numbers are (see MODEL_CARD.md for the model):
  statistic   participant-level cross-validation of LT = a + b * samples, b >= 0 (ranch.crossval): infants random split
              halves (400), adults 10-fold (100 repetitions), 15 and 75 condition means. R2 is a squared correlation, so
              it is blind to sign: `r` columns give the signed correlation with the full condition means.
  grid cells  ("mean" columns, histograms) Monte-Carlo estimates on few rollouts: infants 8 per stimulus sequence, adults
              96 trajectories. They are noisy, adults especially, and their best scores are optimistic.
  best        the cell of record per variable (selected by CV RMSE among cells re-evaluated on fresh seeds:
              sherlock/diagnostics/{adult,infant}_cv_selection.py), scored on the curve averaged over 8 independent seed
              families (adults) or batches (infants). Infant cells whose looking ran past the 200 simulated samples (KL,
              surprisal, total EIG, joint KL) are taken from the 400-sample reruns (joint_scaling_reeval.py `long`).
  no learning a constant number of samples: RMSE of a constant fitted to the training part, R2 undefined.
  no noise    the learner believes its samples exact (epsilon fixed at 1e-4), concept EIG: grid cells only, the best one by
              CV RMSE. For adults every cell takes exactly one sample per trial: a constant.
"""
import contextlib
import glob
import io
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "sherlock", "diagnostics"))
import cv_comparisons as C                                          # noqa: E402
import joint_scaling_paper as J                                     # noqa: E402
from adult_seed_families import EXP2_KEYS                           # noqa: E402
from ranch import crossval, data                                    # noqa: E402
from ranch.linking import Affine, scaled_fit                        # noqa: E402

P1 = f"{data.ROOT}/granch_fast/phase1"
CVD = f"{P1}/cv_selection"
LONG = f"{P1}/joint_scaling/reeval"
VT = data.VIOLATION_TYPES
CELL = ["metric", "setting", "world_EIGs", "V_prior", "alpha_prior", "beta_prior", "sd_epsilon", "sigma_true"]
# row label in the v2 table / panels, variable, the v2 file stems (infants, adults), whether v2's Table 1 has the row
ROWS = [("EIG", "mi_concept", "EIG", "eig", True), ("KL", "kl_concept", "KL", "kl", True),
        ("Surprisal", "surprisal_b", "surprisal_short", "surprisal", True),
        ("No learning", None, "nolearning", "nolearning", True), ("No noise", "lesion", "nonoise", "nonoise", True),
        ("Realized gain (published code)", "eig_code", None, None, False), ("Total EIG", "mi", None, None, False),
        ("Joint KL", "kl", None, None, False)]
PANEL = {"EIG": "EIG", "KL": "KL", "Surprisal": "Surprisal", "No learning": "No Learning", "No noise": "No Noise"}


def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(pattern))]


def infant_batches(m):
    """(Exp-1 batches, Exp-2 batches, simulated samples) of the infant cell of record: the 400-sample reruns if complete."""
    lo = [load(f"{LONG}/results/long_{m}_{e}_f*.json") for e in ("exp1", "exp2")]
    if len(lo[0]) == 8 and len(lo[1]) == 8:
        return lo[0], lo[1], 400
    return load(f"{CVD}/infant_cv/results/final_{m}_exp1_f*.json"), load(f"{CVD}/infant_cv/results/final_{m}_exp2_f*.json"), 200


def signed_r(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 else float("nan")


def grid_scores(cv, grid):
    X = crossval.curve_matrix(grid, cv.conds)
    s = cv.score(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = [signed_r(x, cv.means) for x in X]
    flat = X.std(1) == 0                                            # a constant prediction: R2 undefined
    return grid.assign(rmse=s.rmse.values, r2=np.where(flat, np.nan, s.r2.values), r=r)


def population(pop):
    """Per row label: grid scores, the record's batches (curves in native samples), scores, linking for the figures."""
    cv = crossval.infants(reps=400) if pop == "infants" else crossval.adults(reps=100)
    base = C.baselines(cv)
    if pop == "infants":
        g = pd.read_csv(f"{P1}/infant_curves.csv.gz")
        grids = {m: g[(g.metric == m) & (g.kind != "lesion_infants")] for m in g.metric.unique()}
        grids["lesion"] = g[(g.metric == "mi_concept") & (g.kind == "lesion_infants")]
        cols = [f"bg_{t}" for t in range(1, 11)] + [f"dev_{t}" for t in range(1, 11)]
    else:
        g = pd.read_csv(f"{P1}/adult_preds_selfcons_ext.csv")
        grids = {m: g[g.metric == m] for m in g.metric.unique()}
        le = pd.read_csv(f"{P1}/adult_preds_lesion.csv"); grids["lesion"] = le[le.metric == "mi_concept"]
        cols = [f"bg_{t}" for t in range(1, 12)] + [f"dev_{t}" for t in range(1, 11)]
    out = {}
    for label, m, *_ in ROWS:
        rec = dict(label=label, variable=m)
        if m is None:                                               # no learning: a constant
            rec.update(grid=pd.DataFrame([dict(param_id=0, rmse=base["constant_rmse"], r2=np.nan, r=np.nan)]),
                       mean_rmse=base["constant_rmse"], mean_r2=np.nan, best_rmse=base["constant_rmse"], best_r2=np.nan,
                       best_r=np.nan, n_cells=1, batches=None, ab=(float(cv.means.mean()), 0.0), cell={}, source="constant")
            out[label] = rec; continue
        sc = grid_scores(cv, grids[m].reset_index(drop=True)); sc.insert(0, "param_id", range(len(sc)))
        rec.update(grid=sc, mean_rmse=float(sc.rmse.mean()), mean_r2=float(sc.r2.mean()), n_cells=len(sc))
        if m == "lesion":
            b = sc.sort_values("rmse").iloc[0]
            batches = pd.DataFrame([b[[c for c in cols if c in sc.columns]].astype(float)]); src = "best grid cell (not re-evaluated)"
            cell = {k: (None if pd.isna(b[k]) else float(b[k])) for k in CELL[1:] if k in b}
            sim = None
        elif pop == "infants":
            e1, e2, sim = infant_batches(m)
            batches = pd.DataFrame([q["curve"] for q in e1]); cell = {k: e1[0][k] for k in CELL[1:]}; cell["kind"] = e1[0]["kind"]
            rec.update(past_sim=float(np.mean([q["past_sim"] for q in e1])), exp2=pd.DataFrame([q["curve"] for q in e2]))
            src = f"cell of record, {len(e1)} batches x 32 rollouts per sequence, {sim} simulated samples"
        else:
            e1 = load(f"{CVD}/adult_cv/results/family_{m}_exp1_f*.json"); e2 = load(f"{CVD}/adult_cv/results/family_{m}_exp2_f*.json")
            batches = pd.DataFrame([q["curve"] for q in e1]); cell = {k: e1[0][k] for k in CELL[1:]}; sim = None
            rec.update(exp2=pd.DataFrame([q["curve"] for q in e2]))
            src = f"cell of record, {len(e1)} seed families x 4 rollouts of every stimulus pair"
        mean = batches.mean().to_frame().T
        X = crossval.curve_matrix(pd.concat([mean, batches]), cv.conds)
        s = cv.score(X); flat = X[0].std() == 0
        rec.update(best_rmse=float(s.rmse[0]), best_r2=float("nan") if flat else float(s.r2[0]), best_r=signed_r(X[0], cv.means),
                   best_r2_batch_sd=float(s.r2[1:].std(ddof=1)) if len(batches) > 1 else float("nan"),
                   r2_full=float("nan") if flat else float(crossval.corr2(X[:1], cv.means)[0]),
                   batches=batches, ab=Affine().fit(X[0], cv.means) if not flat else (float(cv.means.mean()), 0.0), cell=cell, source=src, simulated_samples=sim)
        out[label] = rec
    return cv, base, out


def write_cv_files(paper, inf, adu):
    for d in ("crossvalidation", "plots", "generalization"):
        os.makedirs(f"{paper}/data/model_results/{d}", exist_ok=True)
    for label, m, fi, fa, _ in ROWS:
        if fi is None:
            continue
        keep = lambda d: [c for c in CELL[1:] + ["kind", "r"] if c in d.columns]
        gi = inf[label]["grid"]; ga = adu[label]["grid"]
        gi[["param_id", "r2", "rmse"] + keep(gi)].to_csv(f"{paper}/data/model_results/crossvalidation/infant_resnet50_{fi}_CV.csv", index=False)
        ga.assign(mean_rsquared=ga.r2, mean_rmse=ga.rmse * 1000)[["param_id", "mean_rsquared", "mean_rmse"] + keep(ga)].to_csv(
            f"{paper}/data/model_results/crossvalidation/adult_kfold_resnet50_{fa}.csv", index=False)


def write_exp1_plots(paper, cvi, inf, cva, adu):
    ri, ra = [], []
    for label, panel in PANEL.items():
        for pop, rec, rows in (("infants", inf[label], ri), ("adults", adu[label], ra)):
            a, b = rec["ab"]; B = rec["batches"]; cv = cvi if pop == "infants" else cva
            for bi in range(1 if B is None else len(B)):
                for tt, name in (("background", "Familiar"), ("deviant", "Novel")):
                    for t in sorted(cv.conds[cv.conds.trial_type == tt].trial_number.unique()):
                        col = f"bg_{t}" if tt == "background" else (f"dev_{t}" if pop == "infants" else f"dev_{t - 1}")
                        x = np.nan if B is None else float(B.iloc[bi][col])
                        y = a if B is None else a + b * x
                        if pop == "infants":
                            rows.append(dict(param_id=bi, test_type=name, trial_number=t, fam_duration=t - 1, mean_sample=x, scaled_samples=y, type=panel))
                        else:
                            rows.append(dict(param_id=bi, trial_type=name, trial_number=t, mean_sample=x, scaled_samples=y * 1000, type=panel))
    pd.DataFrame(ri).to_csv(f"{paper}/data/model_results/plots/exp1_infant_sim_plot.csv", index=False)
    pd.DataFrame(ra).to_csv(f"{paper}/data/model_results/plots/exp1_adult_sim_plot.csv", index=False)


def exp2(paper, inf, adu):
    """Experiment 2 at the Experiment-1 cells: generalization files (native samples), figure files (scaled) and scores."""
    hi, ha = data.load_exp2_human_infants(), data.load_exp2_human_adults()
    res = {}
    for label, m, *_ in ROWS:
        if m in (None, "lesion"):
            continue
        Bi, Ba = inf[label]["exp2"], adu[label]["exp2"]
        mi = {v: float(Bi[v].mean()) for v in VT}; ma = {k: float(Ba[f"{k[0]}_{k[1]}"].mean()) for k in EXP2_KEYS}
        fi, fa = scaled_fit(mi, hi, VT), scaled_fit(ma, ha, EXP2_KEYS)
        ri = signed_r([mi[v] for v in VT], [hi[v] for v in VT]); ra = signed_r([ma[k] for k in EXP2_KEYS], [ha[k] for k in EXP2_KEYS])
        res[label] = dict(infants=dict(r2=fi["r2"], r=ri, rmse=fi["rmse"], a=fi["a"], b=fi["b"], order=" > ".join(sorted(VT, key=lambda v: -mi[v])),
                                       batches=len(Bi)),
                          adults=dict(r2=fa["r2"], r=ra, rmse_s=fa["rmse"] / 1000, a=fa["a"], b=fa["b"], families=len(Ba),
                                      r2_family_sd=float(np.std([np.corrcoef(Ba.iloc[i][[f"{a}_{b}" for a, b in EXP2_KEYS]].astype(float),
                                                                             [ha[k] for k in EXP2_KEYS])[0, 1] ** 2 for i in range(len(Ba))], ddof=1))))
        if label != "EIG":
            continue
        # the files behind the manuscript's Experiment-2 numbers and figures: the concept EIG at its Experiment-1 cell
        pd.DataFrame([dict(param_id=b, trial_type=v, trial_number=np.nan, mean_sample=float(Bi.iloc[b][v])) for b in range(len(Bi)) for v in VT]
                     ).to_csv(f"{paper}/data/model_results/generalization/infant_generalization.csv", index=False)
        pd.DataFrame([dict(param_id=0, trial_type=k[0], trial_number=k[1], mean_sample=ma[k]) for k in EXP2_KEYS]
                     ).to_csv(f"{paper}/data/model_results/generalization/adult_generalization.csv", index=False)
        for fn, key, name in (("exp2_infant_plot", "trial_type", {"background": "familiar"}), ("exp2_adult_plot", None, {})):
            p = pd.read_csv(f"{data.PAPER}/data/results_plots/{fn}.csv"); p = p[p.value_type != "RANCH"]
            mod = p.copy(); mod["value_type"] = "RANCH"
            if fn == "exp2_infant_plot":
                S = fi["a"] + fi["b"] * Bi[VT].astype(float)
                inv = {"familiar": "background"}
                mod["LT"] = [S[inv.get(t, t)].mean() for t in mod.trial_type]; se = [S[inv.get(t, t)].sem() for t in mod.trial_type]
            else:
                S = fa["a"] + fa["b"] * Ba.astype(float)
                c = [f"{t}_{n}" for t, n in zip(mod.trial_type, mod.trial_number)]
                mod["LT"] = [S[k].mean() for k in c]; se = [S[k].sem() for k in c]
            mod["lb_lt"], mod["ub_lt"] = mod.LT - se, mod.LT + se
            sort = ["trial_type", "value_type"] if fn == "exp2_infant_plot" else ["trial_type", "trial_number", "value_type"]
            pd.concat([p, mod]).sort_values(sort).to_csv(f"{paper}/data/model_results/plots/{fn}.csv", index=False)
    return res


def joint_scaling(paper):
    cvi, cva, gi, ga = J.grids(P1)
    Xi, Xa, yi, ya = crossval.curve_matrix(gi, cvi.conds), crossval.curve_matrix(ga, cva.conds), cvi.means, cva.means
    R, _, B = J.pair_fits(Xi, yi, Xa, ya)
    n = len(yi) + len(ya)
    Sx = Xi.sum(1)[:, None] + Xa.sum(1)[None, :]; Sxx = (Xi ** 2).sum(1)[:, None] + (Xa ** 2).sum(1)[None, :]
    Sxy = (Xi @ yi)[:, None] + (Xa @ ya)[None, :]; Sy = yi.sum() + ya.sum(); Syy = (yi ** 2).sum() + (ya ** 2).sum()
    r2 = (n * Sxy - Sx * Sy) ** 2 / ((n * Sxx - Sx ** 2) * (n * Syy - Sy ** 2))
    off = 100000                                                    # adult cells' ids, so one table describes both populations
    pd.DataFrame(dict(p_i=np.repeat(np.arange(len(gi)), len(ga)), p_a=off + np.tile(np.arange(len(ga)), len(gi)),
                      rsquared=r2.ravel().round(4), rmse=R.ravel().round(4))).to_csv(f"{paper}/data/model_results/joint_scaling_fits.csv.gz", index=False,
                                                          compression={"method": "gzip", "mtime": 0})    # no timestamp: a rerun gives the same bytes
    par = ["V_prior", "alpha_prior", "beta_prior", "sd_epsilon", "sigma_true", "world_EIGs"]
    info = pd.concat([gi[par].assign(param_id=range(len(gi)), population="infants"), ga[par].assign(param_id=off + np.arange(len(ga)), population="adults")])
    info["world_EIGs"] = info.world_EIGs.map(lambda w: float(f"{w:.2g}"))          # printed in the supplement
    info[["param_id", "population"] + par].to_csv(f"{paper}/data/model_results/param_info.csv", index=False)
    con = pd.read_csv(f"{P1}/joint_scaling/joint_scaling_constraints.csv"); con.to_csv(f"{paper}/data/model_results/joint_scaling_constraints.csv", index=False)
    con = con[con.statistic.str.startswith("through")]
    return {s: {r.constraint: dict(joint_rmse=r.joint_rmse, params_infant_adult=r.params_infant_adult) for r in con[con.set == s].itertuples()} for s in con.set.unique()}


def main(paper):
    mr = f"{paper}/data/model_results"; os.makedirs(mr, exist_ok=True)
    cvi, bi, inf = population("infants"); cva, ba, adu = population("adults")
    rows = []
    for label, m, _, _, in_v2 in ROWS:
        i, a = inf[label], adu[label]
        rows.append(dict(row=label, variable=m, in_v2_table=in_v2,
                         infant_mean_rmse=i["mean_rmse"], infant_mean_r2=i["mean_r2"], infant_best_rmse=i["best_rmse"], infant_best_r2=i["best_r2"],
                         adult_mean_rmse=a["mean_rmse"], adult_mean_r2=a["mean_r2"], adult_best_rmse=a["best_rmse"], adult_best_r2=a["best_r2"],
                         infant_best_r=i["best_r"], adult_best_r=a["best_r"], infant_n_cells=i["n_cells"], adult_n_cells=a["n_cells"],
                         infant_best_source=i["source"], adult_best_source=a["source"]))
    pd.DataFrame(rows).to_csv(f"{mr}/table1.csv", index=False)
    write_cv_files(paper, inf, adu)
    write_exp1_plots(paper, cvi, inf, cva, adu)
    e2 = exp2(paper, inf, adu)
    js = joint_scaling(paper)
    rec = [l for l, m, *_ in ROWS if m not in (None, "lesion")]
    cur = lambda d: pd.DataFrame([{"metric": d[l]["variable"], **d[l]["batches"].mean().to_dict()} for l in rec])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print("ADULTS Exp. 1 (10-fold over participants, 75 conditions)"); C.exp1(crossval.adults(reps=100), cur(adu))
        print("ADULTS Exp. 2 (Monte-Carlo spread only)"); C.adult_exp2(f"{CVD}/adult_cv")
        print("INFANTS Exp. 1 (split halves of participants, 15 conditions)"); C.exp1(crossval.infants(reps=400), cur(inf))
        print("INFANTS Exp. 2 (five test types)")
        C.infant_exp2(pd.DataFrame([{"metric": inf[l]["variable"], **inf[l]["exp2"][VT].mean().to_dict()} for l in rec]))
    open(f"{mr}/comparisons.txt", "w").write(buf.getvalue())
    clean = lambda r: {k: v for k, v in r.items() if k not in ("grid", "batches", "exp2", "label")}
    commit = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    past = [l for l in rec if inf[l].get("past_sim", 0) > 0.01]
    res = dict(generated_by="RANCH_model/export_paper_results.py (script written with Claude Fable 5.2 and Opus 5.6; numbers not yet checked by a person)",
               ranch_model_commit=commit, ranch_model_dirty=dirty,
               infant_rows_past_horizon=past, past_horizon_note="infant cells with more than 1% of expected looking past the simulated samples even at 400 samples: "
               "their looking times are approximate" if past else "",
               statistic=dict(infants="participant split halves, 400 splits, 15 condition means", adults="10-fold over participants, 100 repetitions, 75 condition means (s)"),
               baselines=dict(infants=bi, adults=ba), exp1=dict(infants={l: clean(inf[l]) for l in inf}, adults={l: clean(adu[l]) for l in adu}),
               exp2=e2, joint_scaling=js)
    json.dump(res, open(f"{mr}/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    open(f"{mr}/README.md", "w").write(README)
    t = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(t[["row", "infant_mean_rmse", "infant_mean_r2", "infant_best_rmse", "infant_best_r2", "adult_mean_rmse", "adult_mean_r2", "adult_best_rmse", "adult_best_r2",
             "infant_best_r", "adult_best_r"]].round(3).to_string(index=False))
    print(json.dumps({k: {p: {q: (round(v, 3) if isinstance(v, float) else v) for q, v in d.items()} for p, d in e.items()} for k, e in e2.items()}, indent=1))
    print("infant rows with looking past the simulated samples:", past, "| commit", commit, "dirty" if dirty else "clean")


README = """# Model results read by the manuscript

*Generated by `RANCH_model/export_paper_results.py`, a script written with Claude Fable 5.2 and Opus 5.6. Do not edit these files by
hand: rerun the script. The numbers have not yet been re-derived by a person.*

| File | What it holds |
|---|---|
| `table1.csv` | Table 1: per linking variable, mean over grid cells and the cell of record, infants and adults. Rows with `in_v2_table` false are variables the v2 table lacks. |
| `results.json` | Every headline number with its provenance: cells of record, baselines, Experiment 2 fits, joint scaling, and which infant rows look past the simulated samples. |
| `comparisons.txt` | Participant-bootstrap differences in R2 between linking variables. |
| `joint_scaling_constraints.csv` | Best joint fit when chosen parameters must be shared between infants and adults. |

The subfolders hold the same kinds of file the v2 manuscript read, in the same formats, for the corrected model:
`crossvalidation/` (one row per grid cell, per linking variable), `plots/` (figure data; the behaviour rows of the
Experiment 2 files are copied unchanged from `data/results_plots/`), `generalization/` (Experiment 2 predictions of the
concept EIG at its Experiment 1 cell), `joint_scaling_fits.csv.gz` and `param_info.csv`. The v2 model outputs elsewhere
under `data/` are the published record and are left as they were.

Statistics: cross-validation over participants of `LT = a + b * samples` with `b >= 0`. Infants: random split halves.
Adults: 10-fold, fitted on nine folds and scored on the tenth (the v2 code had these swapped). R2 is a squared
correlation and cannot see a reversed prediction: the `r` columns give the signed correlation. See the docstring of the
script for what "mean", "best", "no learning" and "no noise" are.
"""

if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
