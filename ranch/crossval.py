"""Participant-level cross-validation of the linking LT = a + b * samples (b >= 0): the paper's Table-1 statistics.
  infants -- random split-halves of the participants, 100 of them (RANCH_analysis: helper/run_k_fold.R,
             run_splithalf_crossvalidation / repeat_splithalf): link fitted on one half's condition means, scored on the
             other half's, both ways;
  adults  -- 10-fold over participants, condition means over trial type x trial x block length (75 cells): link fitted
             on nine folds, scored on the tenth. The paper's code (run_k_fold) had train and test SWAPPED, fitting on one
             fold and scoring on the other nine; `inverted=True` reproduces it (and the printed .905 / .899 for EIG / KL).
R2 is the squared correlation and RMSE the root mean squared error between held-out condition means and predictions,
averaged over folds and repetitions. Every model is scored on the same splits (fixed seeds), so differences are paired."""
import numpy as np
import pandas as pd

from . import data

INFANT_CONDS = ["trial_type", "trial_number"]
ADULT_CONDS = ["trial_type", "trial_number", "exposure_duration"]


class ParticipantCV:
    """long: one row per trial with `subject`, the condition columns and LT (s)."""

    def __init__(self, long, cond_cols, k, reps, seed):
        g = long.groupby(["subject"] + cond_cols).LT.agg(["sum", "count"]).reset_index()
        self.conds = g[cond_cols].drop_duplicates().sort_values(cond_cols).reset_index(drop=True)
        c = g.merge(self.conds.assign(c=range(len(self.conds))), on=cond_cols).sort_values(["subject", "c"])
        subs = {s: i for i, s in enumerate(sorted(long.subject.unique()))}
        self.S = np.zeros((len(subs), len(self.conds))); self.N = np.zeros_like(self.S)
        self.S[c.subject.map(subs), c.c] = c["sum"]; self.N[c.subject.map(subs), c.c] = c["count"]
        self.k, self.n = k, len(subs)
        rng = np.random.default_rng(seed)
        self.folds = [rng.permutation(self.n) % k for _ in range(reps)]

    @property
    def means(self):
        return self.S.sum(0) / self.N.sum(0)

    def _cell_means(self, weights):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (weights @ self.S) / (weights @ self.N)

    def splits(self, inverted=False):
        """(train, test) condition means per repetition and fold; a condition missing from a part is NaN."""
        for f in self.folds:
            for i in range(self.k):
                held = f == i
                tr, te = (held, ~held) if inverted else (~held, held)
                yield self._cell_means(tr.astype(float)), self._cell_means(te.astype(float))

    def score(self, X, inverted=False):
        """X: (models, conditions) predicted samples in the order of `conds`. DataFrame [rmse, r2], one row per model."""
        X = np.atleast_2d(np.asarray(X, float))
        out, n = np.zeros((2, len(X))), 0
        for ytr, yte in self.splits(inverted):
            a_ok, b_ok = np.isfinite(ytr), np.isfinite(yte)
            x, y = X[:, a_ok], ytr[a_ok]
            xc = x - x.mean(1, keepdims=True)
            sxx = (xc ** 2).sum(1)
            b = np.where(sxx > 0, np.maximum(xc @ y, 0) / np.where(sxx > 0, sxx, 1), 0.0)
            a = y.mean() - b * x.mean(1)
            t, v = X[:, b_ok], yte[b_ok]
            out[0] += np.sqrt(((v - a[:, None] - b[:, None] * t) ** 2).mean(1))
            out[1] += corr2(t, v)
            n += 1
        return pd.DataFrame(dict(rmse=out[0] / n, r2=out[1] / n))

    def score_linear(self):
        """The authors' unreported descriptive baseline (run_splithalf_linmodel): LT ~ exposures + exposures:novel, three
        free parameters fitted on the training part's condition means."""
        e = self.conds.trial_number.values - 1.0
        D = np.column_stack([np.ones_like(e), e, e * (self.conds.trial_type == "deviant").values])
        rm, r2 = [], []
        for ytr, yte in self.splits():
            a_ok, b_ok = np.isfinite(ytr), np.isfinite(yte)
            p = D[b_ok] @ np.linalg.lstsq(D[a_ok], ytr[a_ok], rcond=None)[0]
            rm.append(np.sqrt(np.mean((yte[b_ok] - p) ** 2))); r2.append(corr2(p[None], yte[b_ok])[0])
        return dict(rmse=float(np.mean(rm)), r2=float(np.mean(r2)))

    def bootstrap_r2(self, X, n_boot=2000, seed=1):
        """(boot, models) squared correlations with the condition means of resampled participants (same resample for every
        model): the uncertainty from WHO was tested, which Monte-Carlo intervals leave out."""
        rng = np.random.default_rng(seed)
        X = np.atleast_2d(np.asarray(X, float)); out = np.empty((n_boot, len(X)))
        for i in range(n_boot):
            y = self._cell_means(np.bincount(rng.integers(self.n, size=self.n), minlength=self.n).astype(float))
            ok = np.isfinite(y)
            out[i] = corr2(X[:, ok], y[ok])
        return out


def corr2(X, y):
    xc, yc = X - X.mean(1, keepdims=True), y - y.mean()
    den = (xc ** 2).sum(1) * (yc ** 2).sum()
    return np.where(den > 1e-300, (xc @ yc) ** 2 / np.where(den > 1e-300, den, 1), np.nan)


def infants(reps=100, seed=20261215):
    return ParticipantCV(data.load_infant_exp1(), INFANT_CONDS, 2, reps, seed)


def adults(reps=20, seed=20261215):
    h = data.load_adult_exp1()
    return ParticipantCV(h.assign(LT=h.LT / 1000.0), ADULT_CONDS, 10, reps, seed)


def curve_matrix(curves, conds):
    """Model curves (columns bg_1.., dev_1..: familiar looking by trial, novel looking by number of prior exposures) -> X
    for `score`. The novel stimulus of trial t follows t - 1 exposures; infant tables index novel looking by trial
    (dev_t), adult tables by exposures (dev_D, D = t - 1), told apart by the infants' extra dev_1 (0 exposures)."""
    adult = "bg_11" in curves.columns
    cols = [f"bg_{r.trial_number}" if r.trial_type == "background" else f"dev_{r.trial_number - 1 if adult else r.trial_number}"
            for r in conds.itertuples(index=False)]
    return curves[cols].to_numpy(float)
