"""The December 2026 record next to the published model, on one statistic: participant-level cross-validation (ranch.crossval).
(1) Scores the published model's stored curves (the paper's own plot data, one curve per parameter setting) exactly as the
    record is scored -> granch_fast/phase1/cv_selection/published_cv.csv.
(2) Writes the concept EIG's panels at the cells of record, for the report's side-by-side figures
    -> granch_fast/paper_panels_record.csv (error bars: SE over the 8 independent runs).
(3) Prints the record's amplitudes in model units.
usage: record_vs_published.py        (light: about 20 s)"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(HERE)), HERE]
import export_paper_results as E                                    # noqa: E402
from adult_seed_families import EXP2_KEYS                           # noqa: E402
from ranch import crossval, data                                    # noqa: E402
from ranch.linking import scaled_fit                                # noqa: E402

GF = f"{data.ROOT}/granch_fast"
VT = data.VIOLATION_TYPES


def published(cv, pop):
    d = pd.read_csv(f"{data.PAPER}/data/results_plots/exp1_{pop}_sim_plot.csv")
    tt = "test_type" if "test_type" in d else "trial_type"
    d["tt"] = d[tt].str.lower().map({"familiar": "background", "background": "background", "novel": "deviant", "deviant": "deviant"})
    val = "mean_sample" if "mean_sample" in d else "scaled_samples"        # the infant file stores the samples already mapped to
    if "trial_number" not in d:                                            # seconds, one affine map per setting: same R2 and refit RMSE
        d["trial_number"] = d.fam_duration + 1
    rows = []
    for typ, g in d.groupby("type"):
        m = g.groupby(["param_id", "tt", "trial_number"])[val].mean().unstack([1, 2])
        keys = [(r.trial_type, r.trial_number) for r in cv.conds.itertuples()]
        if not set(keys) <= set(m.columns):
            print(f"  {pop} {typ}: conditions missing from the stored curves, skipped", sorted(set(keys) - set(m.columns))[:4]); continue
        X = m[keys].dropna()
        for inv in ((False, True) if pop == "adult" else (False,)):
            s = cv.score(X.values, inverted=inv)
            rows.append(dict(population=pop, type=typ, folds="as run in v2 (inverted)" if inv else "as described", settings=len(X), incomplete=len(m) - len(X),
                             best_r2=s.r2.max(), mean_r2=s.r2.mean(), r2_at_best_rmse=s.r2[s.rmse.idxmin()], best_rmse=s.rmse.min(), mean_rmse=s.rmse.mean()))
    return rows


def panels(inf, adu):
    rows = []

    def add(fig, tt, x, v, a, b, scale=1.0):
        s = (a + b * v.astype(float)) * scale
        rows.append(dict(figure=fig, trial_type=tt, x=x, mean_sample=v.mean(), scaled=s.mean(), se_stim_scaled=s.sem()))
    (a, b), B = inf["EIG"]["ab"], inf["EIG"]["batches"]
    for t in range(1, 11):
        add("exp1_infants", "familiar", t - 1, B[f"bg_{t}"], a, b); add("exp1_infants", "novel", t - 1, B[f"dev_{t}"], a, b)
    (a, b), B = adu["EIG"]["ab"], adu["EIG"]["batches"]
    for t in range(1, 12):
        add("exp1_adults", "familiar", t, B[f"bg_{t}"], a, b)
    for t in range(1, 11):
        add("exp1_adults", "novel", t + 1, B[f"dev_{t}"], a, b)
    Bi, Ba = inf["EIG"]["exp2"], adu["EIG"]["exp2"]
    fi = scaled_fit({v: float(Bi[v].mean()) for v in VT}, data.load_exp2_human_infants(), VT)
    fa = scaled_fit({k: float(Ba[f"{k[0]}_{k[1]}"].mean()) for k in EXP2_KEYS}, data.load_exp2_human_adults(), EXP2_KEYS)
    for v in VT:
        add("exp2_infants", "familiar" if v == "background" else v, np.nan, Bi[v], fi["a"], fi["b"])
    for v, t in EXP2_KEYS:
        add("exp2_adults", "familiar" if v == "fam" else v, t, Ba[f"{v}_{t}"], fa["a"], fa["b"], 1e-3)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cvi, _, inf = E.population("infants"); cva, _, adu = E.population("adults")
    pub = pd.DataFrame(published(cvi, "infant") + published(cva, "adult"))
    pub.to_csv(f"{GF}/phase1/cv_selection/published_cv.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print("PUBLISHED MODEL, stored curves, participant-level CV\n", pub.round(3).to_string(index=False))
    panels(inf, adu).to_csv(f"{GF}/paper_panels_record.csv", index=False)
    print("\nAMPLITUDES IN MODEL UNITS (infants: familiar after 9 exposures / none, novel / familiar after 9; adults: familiar trial 11 / 1, "
          "mean novel / familiar trial 11, first-trial drop)")
    for l in ("EIG", "KL", "Surprisal", "Realized gain (published code)", "Total EIG", "Joint KL"):
        i, a = inf[l]["batches"].mean(), adu[l]["batches"].mean()
        nov = a[[f"dev_{t}" for t in range(1, 11)]].mean()
        print(f"  {l:32s} infants {i.bg_10 / i.bg_1:.2f} {i.dev_10 / i.bg_10:.2f} (first {i.bg_1:.1f} samples) | adults {a.bg_11 / a.bg_1:.2f} "
              f"{nov / a.bg_11:.2f} drop {1 - a.bg_2 / a.bg_1:.0%} (first {a.bg_1:.1f})")
