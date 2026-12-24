"""export_paper_results.py: the files the manuscript reads, regenerated from the committed record into an empty folder."""
import json
import os

import pandas as pd
import pytest

import export_paper_results as E
from make_golden import record_numbers

MODELS = ["EIG", "KL", "Surprisal"]


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("paper")
    E.main(str(d))
    return f"{d}/data/model_results"


def test_table1_has_the_manuscript_rows_and_sensible_values(out):
    t = pd.read_csv(f"{out}/table1.csv").set_index("row")
    assert list(t.index[:5]) == MODELS + ["No learning", "No noise"] and t.in_v2_table[:5].all()
    for pop, lo, hi in (("infant", 3.0, 5.0), ("adult", 0.2, 0.6)):                  # seconds in both populations
        assert t[f"{pop}_best_rmse"].between(lo, hi).all()
        const = t.loc["No learning"]
        assert const[f"{pop}_best_rmse"] == const[f"{pop}_mean_rmse"] and pd.isna(const[f"{pop}_best_r2"])   # a constant
        assert (t.loc[MODELS, f"{pop}_best_rmse"] < const[f"{pop}_best_rmse"]).all()                         # every model beats it
        assert (t.loc[MODELS, f"{pop}_best_r2"] > t.loc[MODELS, f"{pop}_mean_r2"]).all()


def test_table1_agrees_with_results_json(out):
    t = pd.read_csv(f"{out}/table1.csv").set_index("row")
    r = json.load(open(f"{out}/results.json"))
    for m in MODELS:
        assert t.loc[m, "infant_best_r2"] == pytest.approx(r["exp1"]["infants"][m]["best_r2"])
        assert t.loc[m, "adult_best_rmse"] == pytest.approx(r["exp1"]["adults"][m]["best_rmse"])
    assert set(r["infant_rows_past_horizon"]) == {"Total EIG"}                       # not a row of the manuscript's table
    assert all(r["exp1"]["infants"][m]["simulated_samples"] == 400 for m in ("KL", "Surprisal"))


def test_record_matches_the_golden(out):
    """The numbers the manuscript uses, pinned (golden.json is regenerated only deliberately, by make_golden.py)."""
    golden = json.load(open(f"{os.path.dirname(os.path.abspath(__file__))}/golden.json"))["record"]
    now = record_numbers(json.load(open(f"{out}/results.json")))
    assert set(now) == set(golden)
    for key, vals in golden.items():
        for k, v in vals.items():
            assert now[key][k] == pytest.approx(v, abs=1e-3, nan_ok=True), (key, k)


def test_grid_files_keep_the_v2_formats(out):
    for f in ("EIG", "KL", "surprisal_short", "nonoise", "nolearning"):
        d = pd.read_csv(f"{out}/crossvalidation/infant_resnet50_{f}_CV.csv")
        assert {"param_id", "r2", "rmse"} <= set(d.columns) and d.rmse.between(3, 6).all()
    for f in ("eig", "kl", "surprisal", "nonoise", "nolearning"):
        d = pd.read_csv(f"{out}/crossvalidation/adult_kfold_resnet50_{f}.csv")
        assert {"param_id", "mean_rsquared", "mean_rmse"} <= set(d.columns) and d.mean_rmse.between(200, 700).all()   # ms, as in v2


def test_joint_scaling_ids_resolve_to_one_population_each(out):
    fits = pd.read_csv(f"{out}/joint_scaling_fits.csv.gz")
    info = pd.read_csv(f"{out}/param_info.csv").set_index("param_id")
    assert info.index.is_unique and len(fits) == (info.population == "infants").sum() * (info.population == "adults").sum()
    assert (info.loc[fits.p_i.unique(), "population"] == "infants").all()
    assert (info.loc[fits.p_a.unique(), "population"] == "adults").all()
