"""The gate check: whether the estimator's sign gates converge, and a variant in which they do."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imputation_paper.cli import gates as gate_cli
from imputation_paper.cli.tables import _gate_tables, _read_long
from imputation_paper.experiments.gates import (
    GATE_L2,
    GateFit,
    recording_gates,
    weighted_log_loss,
)

RUNS = Path(__file__).resolve().parents[1] / "runs"

#: Each committed gate-check run and the harness run whose fits it repeats.
RUN_PAIRS = [
    ("scf-to-cps-gates", "scf-to-cps-harness"),
    ("scf-to-cps-gates-2025", "scf-to-cps-harness-2025"),
    ("scf-to-cps-gates-scale", "scf-to-cps-harness-scale"),
    ("scf-to-cps-gates-scale-2025", "scf-to-cps-harness-scale-2025"),
]
SCALE_RUNS = ["scf-to-cps-gates-scale", "scf-to-cps-gates-scale-2025"]
MINIMAL_RUNS = ["scf-to-cps-gates", "scf-to-cps-gates-2025"]
TASK_RUNS = ["scf-wealth-gates", "scf-wealth-gates-2025", "cps-components-gates"]


def _signed_donors(seed: int = 0, n: int = 600) -> pd.DataFrame:
    """Donors with one signed target (negative, zero and positive rows)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    wealth = np.where(rng.uniform(size=n) < 0.2, 0.0, x + rng.normal(size=n))
    return pd.DataFrame({"x": x, "wealth": wealth, "weight": rng.uniform(1.0, 9.0, n)})


def test_weighted_log_loss_has_a_known_answer() -> None:
    proba = np.array([[0.5, 0.5], [0.25, 0.75]])
    loss = weighted_log_loss(
        proba, np.array([0, 1]), np.array([0, 1]), np.array([1.0, 3.0])
    )
    assert loss == pytest.approx((-np.log(0.5) - 3 * np.log(0.75)) / 4)
    # The scale of the weights does not enter.
    assert loss == pytest.approx(
        weighted_log_loss(
            proba, np.array([0, 1]), np.array([0, 1]), np.array([100.0, 300.0])
        )
    )


def test_a_gate_fit_reports_whether_its_loss_rose() -> None:
    assert GateFit(n_columns=3, first_loss=0.2, last_loss=5.0).loss_rose
    assert not GateFit(n_columns=3, first_loss=0.2, last_loss=0.01).loss_rose


def test_recording_puts_the_package_back_as_it_was() -> None:
    qrf = pytest.importorskip("populace.fit.qrf")
    fit_before, make_before = qrf.RegimeGatedQRF._fit_gate, qrf._make_gate
    with (
        pytest.raises(RuntimeError, match="stop"),
        recording_gates([], converging=True),
    ):
        assert qrf.RegimeGatedQRF._fit_gate is not fit_before
        assert qrf._make_gate is not make_before
        raise RuntimeError("stop")
    assert qrf.RegimeGatedQRF._fit_gate is fit_before
    assert qrf._make_gate is make_before


def test_recording_alone_leaves_the_fit_and_the_draws_unchanged() -> None:
    fit_module = pytest.importorskip("populace.fit")
    donors = _signed_donors()
    table = donors.loc[:, ["x", "wealth"]]
    weights = donors["weight"].to_numpy()

    def draw() -> np.ndarray:
        fitted = fit_module.RegimeGatedQRF(seed=3).fit(
            table, ["x"], ["wealth"], weights=weights
        )
        return fitted.predict(table.loc[:, ["x"]])["wealth"].to_numpy()

    plain = draw()
    records: list[GateFit] = []
    with recording_gates(records):
        recorded = draw()
    np.testing.assert_array_equal(plain, recorded)
    assert len(records) == 1
    assert records[0].n_columns == 1
    assert np.isfinite([records[0].first_loss, records[0].last_loss]).all()
    assert not records[0].loss_rose


def test_converging_gates_get_mean_one_weights_and_the_l2_setting(monkeypatch) -> None:
    qrf = pytest.importorskip("populace.fit.qrf")
    fit_module = pytest.importorskip("populace.fit")
    seen: list[tuple[float, float]] = []
    package_fit = qrf.RegimeGatedQRF._fit_gate

    def spy(self, features, labels, weights, rng):
        gate = package_fit(self, features, labels, weights, rng)
        seen.append((float(np.mean(weights)), gate.get_params()["l2_regularization"]))
        return gate

    monkeypatch.setattr(qrf.RegimeGatedQRF, "_fit_gate", spy)
    donors = _signed_donors(seed=1)
    table = donors.loc[:, ["x", "wealth"]]
    weights = donors["weight"].to_numpy()
    for converging in (False, True):
        with recording_gates([], converging=converging):
            fit_module.RegimeGatedQRF(seed=0).fit(
                table, ["x"], ["wealth"], weights=weights
            )
    assert seen[0] == (pytest.approx(weights.mean()), 0.0)
    assert seen[1] == (pytest.approx(1.0), GATE_L2)


def test_run_directories_follow_the_harness_names() -> None:
    assert gate_cli.default_gate_run_dir("populace-scale") == Path(
        "runs/scf-to-cps-gates-scale"
    )
    assert gate_cli.default_gate_run_dir("minimal", 2025) == Path(
        "runs/scf-to-cps-gates-2025"
    )


def test_task_run_directories_carry_the_task_and_the_wave() -> None:
    assert gate_cli.default_task_gate_run_dir("cps_components") == Path(
        "runs/cps-components-gates"
    )
    assert gate_cli.default_task_gate_run_dir("scf_wealth", 2025) == Path(
        "runs/scf-wealth-gates-2025"
    )


def test_unknown_arm_is_refused() -> None:
    with pytest.raises(SystemExit, match="Unknown arm"):
        gate_cli.run_gate_check(arms=["no_such_arm"])


def test_unknown_task_is_refused() -> None:
    with pytest.raises(SystemExit, match="Unknown task"):
        gate_cli.run_task_gate_check(task="no_such_task")


def test_gates_are_matched_to_targets_by_columns_or_by_order() -> None:
    first = GateFit(n_columns=3, first_loss=0.5, last_loss=0.1)
    second = GateFit(n_columns=4, first_loss=0.2, last_loss=9.0)
    chained = gate_cli._gate_rows([first, second], 3, ["a", "b"], chained=True)
    assert chained["gate_loss_rose.a"] == 0.0
    assert chained["gate_loss_rose.b"] == 1.0
    # A chained fit that built one gate names its target by the column count.
    only_b = gate_cli._gate_rows([second], 3, ["a", "b"], chained=True)
    assert set(only_b) == {"gate_first_loss.b", "gate_last_loss.b", "gate_loss_rose.b"}
    # An unchained fit gives every gate the predictors alone.
    same = GateFit(n_columns=3, first_loss=0.2, last_loss=9.0)
    unchained = gate_cli._gate_rows([first, same], 3, ["a", "b"], chained=False)
    assert unchained["gate_loss_rose.a"] == 0.0
    assert unchained["gate_loss_rose.b"] == 1.0
    with pytest.raises(RuntimeError, match="cannot be matched"):
        gate_cli._gate_rows([first], 3, ["a", "b"], chained=False)


def test_the_converging_arms_are_not_registered_methods() -> None:
    from imputation_paper import methods

    converging = [key for key, arm in gate_cli.ARMS.items() if arm.converging]
    assert converging == [
        "populace_fit_converging_gate",
        "populace_fit_unweighted_converging_gate",
    ]
    for key in converging:
        assert key not in methods.REGISTRY
        assert gate_cli.ARMS[key].registry_key in methods.REGISTRY


@pytest.mark.parametrize(("run", "harness"), RUN_PAIRS)
def test_registered_arms_reproduce_the_harness_run(run: str, harness: str) -> None:
    # Recording a gate changes nothing, so every registered arm (the
    # estimator, its unweighted and unchained ablations and the
    # net-worth-derived variant) must score exactly as in the committed run,
    # on every metric of the scorecard and every seed.
    long = pd.read_csv(RUNS / run / "gates_long.csv")
    committed = _read_long(RUNS / harness, "harness_long.csv")
    assert committed is not None
    registered = [
        key for key in long["method"].unique() if not gate_cli.ARMS[key].converging
    ]
    assert {"populace_fit", "populace_fit_unweighted", "populace_fit_unchained"} <= set(
        registered
    )
    for key in registered:
        theirs = committed[committed["method"] == key].set_index(["seed", "metric"])[
            "value"
        ]
        assert len(theirs) > 0, key
        ours = long[long["method"] == key].set_index(["seed", "metric"])["value"]
        shared = ours.index.intersection(theirs.index)
        assert len(shared) == len(theirs)
        np.testing.assert_allclose(
            ours.loc[shared].to_numpy(), theirs.loc[shared].to_numpy(), rtol=1e-12
        )


#: Splits (of ten) on which the net-worth gate's loss rose, by run and arm.
#: These are the counts the paper prints.
LOSS_ROSE = {
    "scf-to-cps-gates-scale": {
        "populace_fit": 8,
        "populace_fit_unweighted": 7,
        "populace_fit_unchained": 1,
    },
    "scf-to-cps-gates-scale-2025": {
        "populace_fit": 6,
        "populace_fit_unweighted": 4,
        "populace_fit_unchained": 0,
    },
}


@pytest.mark.parametrize("run", SCALE_RUNS)
def test_the_net_worth_gate_fails_as_shipped_at_production_scale(run: str) -> None:
    long = pd.read_csv(RUNS / run / "gates_long.csv")
    rose = long[long["metric"] == "gate_loss_rose.networth"].pivot(
        index="seed", columns="method", values="value"
    )
    assert len(rose) == 10
    for key, count in LOSS_ROSE[run].items():
        assert rose[key].sum() == count, key
    # With gates that converge it does not fail.
    assert rose["populace_fit_converging_gate"].sum() == 0
    assert rose["populace_fit_unweighted_converging_gate"].sum() == 0
    assert "populace_fit_derived" not in rose.columns
    # The gates of the three components converge in every arm.
    others = long[
        long["metric"].str.startswith("gate_loss_rose.")
        & (long["metric"] != "gate_loss_rose.networth")
    ]
    assert len(others) == len(gate_cli.ARMS) * 3 * 10
    assert others["value"].sum() == 0


@pytest.mark.parametrize("run", MINIMAL_RUNS)
def test_no_gate_fails_in_the_minimal_profile(run: str) -> None:
    long = pd.read_csv(RUNS / run / "gates_long.csv")
    manifest = json.loads((RUNS / run / "manifest.json").read_text())
    assert manifest["arms_skipped_without_components"] == ["populace_fit_derived"]
    rose = long[long["metric"].str.startswith("gate_loss_rose.")]
    assert len(rose) == (len(gate_cli.ARMS) - 1) * 2 * 10
    assert rose["value"].sum() == 0


@pytest.mark.parametrize("run", TASK_RUNS)
def test_no_gate_fails_in_the_within_survey_tasks(run: str) -> None:
    long = pd.read_csv(RUNS / run / "gates_long.csv")
    manifest = json.loads((RUNS / run / "manifest.json").read_text())
    assert manifest["methods"] == list(gate_cli.TASK_METHODS)
    assert sorted(long["method"].unique()) == sorted(gate_cli.TASK_METHODS)
    assert sorted(long["seed"].unique()) == manifest["seeds"] == list(range(10))
    rose = long[long["metric"].str.startswith("gate_loss_rose.")]
    assert len(rose) == len(gate_cli.TASK_METHODS) * len(manifest["targets"]) * 10
    assert rose["value"].sum() == 0


def test_gate_table_counts_splits_and_prints_no_bold(tmp_path: Path) -> None:
    rows = []
    for seed in range(4):
        values = {
            "populace_fit": (0.80, 0.30, float(seed < 3)),
            "populace_fit_converging_gate": (0.74, 0.07, 0.0),
            "populace_fit_derived": (0.74, 0.07, None),
        }
        for method, (auc, negative, rose) in values.items():
            metrics = {
                "c2st_auc": auc,
                "negative_share.networth": negative,
                "holdout_negative_share.networth": 0.08,
            }
            if rose is not None:
                metrics["gate_loss_rose.networth"] = rose
            rows += [
                {"method": method, "seed": seed, "metric": m, "value": v}
                for m, v in metrics.items()
            ]
    run = tmp_path / "scf-to-cps-gates-scale"
    run.mkdir()
    pd.DataFrame(rows).to_csv(run / "gates_long.csv", index=False)
    out = tmp_path / "tables"
    out.mkdir()
    written: list[str] = []
    _gate_tables(tmp_path, out, written)
    assert written == ["gates.tex"]
    text = (out / "gates.tex").read_text()
    assert "textbf" not in text
    assert "SCF holdout & -- & 0.080 (0.000) & --" in text
    assert "microcosm-fit & 0.800 (0.000) & 0.300 (0.000) & 3 of 4 \\\\" in text
    assert (
        r"\quad -- gates that converge & 0.740 (0.000) & 0.070 (0.000) & 0 of 4" in text
    )
    assert r"\quad -- net worth derived & 0.740 (0.000) & 0.070 (0.000) & --" in text


def test_the_constrained_hot_deck_comparison_quotes_the_committed_runs() -> None:
    # The constrained hot deck was added to the population view after the gate
    # check, so Section 5.5 restates its margin over the estimator with gates
    # that converge. The sentence must match the two production-scale runs.
    shipped, converging, seeds_above = [], [], []
    for run, harness in RUN_PAIRS:
        if run not in SCALE_RUNS:
            continue
        gates = pd.read_csv(RUNS / run / "gates_long.csv")
        gates = gates[gates["metric"] == "c2st_auc"].pivot(
            index="seed", columns="method", values="value"
        )
        committed = _read_long(RUNS / harness, "harness_long.csv")
        assert committed is not None
        deck = committed[
            (committed["metric"] == "c2st_auc")
            & (committed["method"] == "statmatch_constrained_hotdeck")
        ].set_index("seed")["value"]
        assert len(deck) == len(gates) == 10
        shipped.append(100 * (deck - gates["populace_fit"]).mean())
        gap = deck - gates["populace_fit_converging_gate"]
        converging.append(100 * gap.mean())
        seeds_above.append(int((gap > 0).sum()))
    assert [round(value, 1) for value in converging] == [2.1, 2.8]
    assert [round(value, 1) for value in shipped] == [0.6, 0.7]
    assert seeds_above == [10, 10]
    results = RUNS.parent / "paper" / "sections" / "results.tex"
    text = " ".join(results.read_text().split())
    assert "Six statements above use the full estimator's production-scale AUC" in text
    assert (
        "Sixth, the constrained hot deck's AUC is 2.1 points above the estimator's, "
        "and 2.8 on the 2025 wave, on all ten seeds of each wave. The figures as "
        "shipped give 0.6 and 0.7 points."
    ) in text
