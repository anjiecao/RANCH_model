"""Condition curves of every infant Exp.-1 grid cell (setting x variable x w), from the stored trajectories: one row per
cell with bg_1..bg_10 / dev_1..dev_10 (expected samples, no cap). With this table every infant fit statistic, the joint
scaling and the robustness analyses are light and run anywhere; the trajectories (1.7 GB) stay on the cluster. Also
prints the smallest offset surprisal per sigma_true (is the negative-value rule ever used by surprisal_b?).
usage: infant_curves.py TRAJ_DIR OUT_CSV_GZ [procs]   (TRAJ_DIR holds infant_traj_{selfcons,selfcons_ext,lesion}.npz)"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from granch_fast.metrics import expected_samples                    # noqa: E402
from ranch import pipeline                                          # noqa: E402
from ranch.settings import spec                                     # noqa: E402

TRAJ, OUT = sys.argv[1], sys.argv[2]
PROCS = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
FILES = (("selfcons_base", "infant_traj_selfcons.npz"), ("selfcons_ext", "infant_traj_selfcons_ext.npz"), ("lesion_infants", "infant_traj_lesion.npz"))


def tail_inf(tr, w):
    """metrics.expected_samples(max_obs=inf), vectorized over leading axes."""
    p = w / (np.maximum(tr, 0.0) + w)
    cp = np.cumprod(1.0 - p, axis=-1)
    return 1.0 + cp[..., :-1].sum(-1) + cp[..., -1] / p[..., -1]


def one(args):
    kind, si, s, tr, metrics, cond = args
    sp, rows, lo = spec(s, kind), [], {}
    grid = pipeline.W_INFANT["selfcons" if kind.startswith("selfcons") else kind]
    for dm, ws in grid.items():
        base = "surprisal" if dm == "surprisal_b" else dm
        if base not in metrics or dm == "surprisal":
            continue
        x = tr[:, :, metrics.index(base), :].astype(float) + (sp.surprisal_offset if dm == "surprisal_b" else 0.0)
        lo[dm] = float(x.min())
        for w in ws:
            es = pd.Series(tail_inf(x, w).mean(1)).groupby(cond).mean()
            rows.append(dict(kind=kind, setting=si, metric=dm, world_EIGs=w, **es.to_dict()))
    return rows, (kind, float(s["sigma_true"]), lo)


if __name__ == "__main__":
    t = np.random.default_rng(0).uniform(1e-4, 1e-2, 50)
    assert np.isclose(tail_inf(t, 1e-5), expected_samples(t, 1e-5, max_obs=np.inf))
    out, mins = [], []
    for kind, fn in FILES:
        z = np.load(f"{TRAJ}/{fn}", allow_pickle=True)
        traj, metrics, S = z["traj"], [str(m) for m in z["metrics"]], pd.DataFrame(z["settings"])
        cond = [("bg_" if a == "background" else "dev_") + str(b) for a, b in zip(z["trial_type"], z["trial_number"])]
        with Pool(PROCS) as pool:
            for rows, lo in pool.imap_unordered(one, ((kind, i, S.iloc[i], traj[i], metrics, cond) for i in range(len(S)))):
                d = pd.DataFrame(rows)
                for c in S.columns:
                    d[c] = S.iloc[int(d.setting.iloc[0])][c]
                out.append(d); mins.append(lo)
        print(kind, traj.shape, flush=True)
    d = pd.concat(out).sort_values(["kind", "setting", "metric", "world_EIGs"])
    d.to_csv(OUT, index=False, float_format="%.10g")
    print(len(d), "cells ->", OUT)
    m = pd.DataFrame([dict(kind=k, sigma_true=s, min_offset_surprisal=v.get("surprisal_b", np.nan)) for k, s, v in mins])
    print(m.groupby(["kind", "sigma_true"]).min_offset_surprisal.min().to_string())
