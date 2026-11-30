"""The receiver check: the SCF-to-CPS fits with SCF holdout households as receivers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imputation_paper.cli import receivers
from imputation_paper.cli.tables import _read_long, _receiver_tables

RUNS = Path(__file__).resolve().parents[1] / "runs"

#: Each committed receiver-check run and the harness run whose fits it repeats.
RUN_PAIRS = [
    ("scf-to-cps-receivers", "scf-to-cps-harness"),
    ("scf-to-cps-receivers-2025", "scf-to-cps-harness-2025"),
    ("scf-to-cps-receivers-scale", "scf-to-cps-harness-scale"),
    ("scf-to-cps-receivers-scale-2025", "scf-to-cps-harness-scale-2025"),
]


def test_run_directories_follow_the_harness_names() -> None:
    assert receivers.default_receiver_run_dir("minimal") == Path(
        "runs/scf-to-cps-receivers"
    )
    assert receivers.default_receiver_run_dir("populace-scale", 2025) == Path(
        "runs/scf-to-cps-receivers-scale-2025"
    )


def test_tail_ratios_are_one_when_the_receivers_hold_the_holdout_values() -> None:
    rng = np.random.default_rng(0)
    values = rng.lognormal(sigma=2.0, size=2_000)
    weights = rng.uniform(1.0, 3.0, size=2_000)
    scores = receivers.tail_ratios(values, weights, values, weights)
    assert scores["q90_ratio"] == pytest.approx(1.0)
    assert scores["q99_ratio"] == pytest.approx(1.0)
    # The share strictly above a quantile is the rest of the weight, up to one row.
    assert scores["share_above_q90"] == pytest.approx(0.10, abs=0.002)
    assert scores["share_above_q99"] == pytest.approx(0.01, abs=0.002)


def test_tail_ratios_follow_the_scale_of_the_imputed_values() -> None:
    rng = np.random.default_rng(1)
    values = rng.lognormal(sigma=1.5, size=1_000)
    weights = np.ones(1_000)
    scores = receivers.tail_ratios(0.5 * values, weights, values, weights)
    assert scores["q99_ratio"] == pytest.approx(0.5)
    assert scores["share_above_q99"] < 0.01


def test_tail_ratios_use_each_files_own_weights() -> None:
    # The same values on both sides. Receivers whose weight sits on the low
    # values have a lower q90 than a holdout whose weight sits on the high ones.
    values = np.arange(1.0, 101.0)
    low = np.where(values <= 50, 9.0, 1.0)
    high = np.where(values > 50, 9.0, 1.0)
    assert receivers.tail_ratios(values, low, values, high)["q90_ratio"] < 1.0
    assert receivers.tail_ratios(values, high, values, low)["q90_ratio"] > 1.0
    assert receivers.tail_ratios(values, low, values, low)["q90_ratio"] == 1.0


def test_income_comparison_reads_ratios_and_shares_above() -> None:
    rng = np.random.default_rng(2)
    income = rng.lognormal(sigma=1.0, size=5_000)
    weights = rng.uniform(1.0, 2.0, size=5_000)
    same = receivers.income_comparison(income, weights, income, weights)
    assert same["income_q99_ratio"] == pytest.approx(1.0)
    assert same["share_above_scf_income_q99"] == pytest.approx(0.01, abs=0.001)
    halved = receivers.income_comparison(0.5 * income, weights, income, weights)
    assert halved["income_q95_ratio"] == pytest.approx(0.5)
    assert halved["share_above_scf_income_q95"] < 0.05


def test_unknown_method_is_refused() -> None:
    with pytest.raises(SystemExit, match="Unknown method"):
        receivers.run_receiver_check(methods=["no_such_method"])


@pytest.mark.parametrize(("run", "harness"), RUN_PAIRS)
def test_cps_receivers_reproduce_the_harness_run(run: str, harness: str) -> None:
    # The first draw of each fit is the harness's own, so the ratios with CPS
    # receivers must equal the committed run's for every method, seed and
    # target. That is what makes the SCF-receiver column "the same fit".
    long = pd.read_csv(RUNS / run / "receivers_long.csv")
    cps = long[long["receivers"] == "cps"]
    committed = _read_long(RUNS / harness, "harness_long.csv")
    assert committed is not None
    compared = 0
    for level in ("q90", "q99"):
        ours = cps[cps["metric"] == f"{level}_ratio"]
        for (method, seed, target), value in ours.set_index(
            ["method", "seed", "target"]
        )["value"].items():
            theirs = committed[
                (committed["method"] == method)
                & (committed["seed"] == seed)
                & (committed["metric"] == f"{level}_ratio.{target}")
            ]["value"]
            assert len(theirs) == 1, (method, seed, target)
            assert value == pytest.approx(theirs.iloc[0], rel=1e-12)
            compared += 1
    assert compared == len(cps[cps["metric"].str.endswith("_ratio")])


@pytest.mark.parametrize(("run", "_harness"), RUN_PAIRS)
def test_each_run_holds_both_receiver_files_for_every_fit(
    run: str, _harness: str
) -> None:
    long = pd.read_csv(RUNS / run / "receivers_long.csv")
    manifest = json.loads((RUNS / run / "manifest.json").read_text())
    assert sorted(long["method"].unique()) == sorted(receivers.DEFAULT_METHODS)
    assert manifest["methods_requested"] == list(receivers.DEFAULT_METHODS)
    assert manifest["scf_holdout_copies"] == receivers.HOLDOUT_COPIES
    counts = long.groupby(["method", "seed", "target", "metric"])["receivers"].apply(
        lambda s: tuple(sorted(s))
    )
    assert set(counts) == {("cps", "scf_holdout")}
    assert sorted(long["seed"].unique()) == manifest["seeds"] == list(range(10))
    income = pd.read_csv(RUNS / run / "receiver_income.csv")
    assert len(income) == 2 * len(receivers.INCOME_LEVELS)
    assert income["value"].between(0.0, 2.0).all()


def test_receiver_table_prints_one_row_per_method_and_no_bold(tmp_path: Path) -> None:
    rows = [
        {
            "method": method,
            "seed": seed,
            "receivers": file,
            "target": "networth",
            "metric": "q99_ratio",
            "value": base + 0.1 * seed,
        }
        for method in ("populace_fit", "weighted_marginal")
        for seed in (0, 1)
        for file, base in (("cps", 0.6), ("scf_holdout", 1.0))
    ]
    for name in ("scf-to-cps-receivers", "scf-to-cps-receivers-scale"):
        (tmp_path / name).mkdir()
        pd.DataFrame(rows).to_csv(tmp_path / name / "receivers_long.csv", index=False)
    out = tmp_path / "tables"
    out.mkdir()
    written: list[str] = []
    _receiver_tables(tmp_path, out, written)
    assert written == ["receivers.tex"]
    text = (out / "receivers.tex").read_text()
    assert "textbf" not in text
    assert text.count("microcosm-fit &") == 1
    assert "microcosm-fit & 0.650 (0.071) & 1.05 (0.071) & 0.650" in text
    assert r"\multicolumn{2}{c}{Minimal profile}" in text
