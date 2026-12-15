"""ranch.crossval: the Table-1 statistics (participant-level cross-validation of the linking)."""
import numpy as np
import pandas as pd
import pytest

from conftest import PAPER, ROOT
from ranch import crossval as C


@pytest.fixture(scope="module")
def adults():
    return C.adults(reps=2)


def _published(typ, conds):
    p = pd.read_csv(f"{PAPER}/data/results_plots/exp1_adult_sim_plot.csv")
    p = p[p.type == typ].assign(trial_type=lambda d: d.trial_type.map({"Familiar": "background", "Novel": "deviant"}))
    X = p.pivot_table(index="param_id", columns=["trial_type", "trial_number", "fam_duration"], values="mean_sample")
    return X[[tuple(r) for r in conds.itertuples(index=False)]]


@pytest.mark.parametrize("typ", ["EIG", "KL"])
def test_swapped_folds_reproduce_the_published_adult_r2(adults, typ):
    """The paper's run_k_fold fits on one fold and scores on the other nine. Scored that way its stored curves give its own
    posted R2 for every parameter setting; scored as the paper describes (fit on nine), R2 is about .2 lower."""
    v = pd.read_csv(f"{ROOT}/sherlock/logs/revision_2026-09-24/fit_statistics_validation.csv")
    posted = v[(v.population == "adults") & (v.variable == typ)].set_index("param_id").paper_r2
    X = _published(typ, adults.conds)
    assert len(X) == 162
    r2 = adults.score(X.values, inverted=True).r2.values
    assert np.abs(r2 - posted.loc[X.index].values).max() < 0.004
    assert adults.score(X.values).r2.mean() < r2.mean() - 0.15


def test_training_part_is_the_larger_one(adults):
    """Guards against the swap: with inverted=False the link is fitted on nine folds' participants."""
    f = adults.folds[0]
    ytr, yte = next(iter(adults.splits()))
    assert np.allclose(ytr, adults._cell_means((f != 0).astype(float)), equal_nan=True)
    assert (f != 0).sum() > 8 * (f == 0).sum()


def test_vectorized_score_equals_a_plain_loop():
    I = C.infants(reps=3)
    X = np.random.default_rng(0).uniform(1, 20, (4, len(I.conds))); X[3] = -I.means      # the last one gets slope 0
    got = I.score(X)
    for m in range(4):
        rm, r2 = [], []
        for ytr, yte in I.splits():
            a, b = np.isfinite(ytr), np.isfinite(yte)
            s, c = np.polyfit(X[m, a], ytr[a], 1)
            if s < 0:
                s, c = 0.0, ytr[a].mean()
            rm.append(np.sqrt(np.mean((yte[b] - c - s * X[m, b]) ** 2))); r2.append(np.corrcoef(X[m, b], yte[b])[0, 1] ** 2)
        assert got.rmse[m] == pytest.approx(np.mean(rm)) and got.r2[m] == pytest.approx(np.mean(r2))


def test_curve_matrix_indexing():
    """Infant tables index novel looking by trial, adult tables by the number of prior exposures."""
    inf = pd.DataFrame([{**{f"bg_{t}": t for t in range(1, 11)}, **{f"dev_{t}": 100 + t for t in range(1, 11)}}])
    adu = pd.DataFrame([{**{f"bg_{t}": t for t in range(1, 12)}, **{f"dev_{d}": 100 + d + 1 for d in range(1, 11)}}])
    for df in (inf, adu):
        conds = pd.DataFrame([("background", 3), ("deviant", 5)], columns=["trial_type", "trial_number"])
        assert C.curve_matrix(df, conds).tolist() == [[3, 105]]
