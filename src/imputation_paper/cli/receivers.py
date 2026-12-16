"""``imp receiver-check``: the SCF-to-CPS experiment with SCF receivers.

In the SCF-to-CPS experiment (``imp harness``) the imputed 99th percentile of
net worth falls short of the SCF holdout's for every method that conditions on
the receivers' predictors. This command asks whether the shortfall belongs to
the methods or to the receivers.

For each donor split and method it fits once, exactly as ``imp harness``
does, and imputes onto two receiver files:

* ``cps`` -- the experiment's own receivers, the fixed sample of CPS
  households. This is the draw behind the paper's tables, so its ratios must
  equal the committed harness run's (a test checks that).
* ``scf_holdout`` -- the SCF holdout households of the same split, described
  by the same shared predictors and carrying their SCF weights. Each household
  appears :data:`HOLDOUT_COPIES` times, which gives a receiver file of about
  the size of the CPS one and averages over the draw.

Both are scored against the same reference, the holdout's own weighted
quantiles of each target. With the holdout households as receivers a method
that draws correctly given the predictors returns a ratio of 1.

The command also compares the two receiver files' income distributions, read
directly off the data: the CPS receivers' weighted income percentiles over the
full SCF sample's, and the share of CPS receivers above the SCF's percentiles.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from imputation_paper import methods as method_registry
from imputation_paper.cli.harness import PROFILE_RECEIVER_YEARS, default_run_dir
from imputation_paper.experiments import metrics
from imputation_paper.experiments.holdout import split_frame

#: Methods run by default: the three the paper names as sharing the shortfall
#: (the estimator and two hot decks) and the draw that conditions on nothing.
DEFAULT_METHODS: tuple[str, ...] = (
    "populace_fit",
    "statmatch_hotdeck",
    "statmatch_rand_hotdeck",
    "weighted_marginal",
)

#: Times each SCF holdout household appears in the SCF receiver file.
HOLDOUT_COPIES = 20

#: Quantile levels of the tail ratios, as in the harness's tail metrics.
QUANTILES: tuple[tuple[str, float], ...] = (("q90", 0.90), ("q99", 0.99))

#: The income predictor both surveys share, and the levels compared.
INCOME_COLUMN = "income"
INCOME_LEVELS: tuple[tuple[str, float], ...] = (
    ("q90", 0.90),
    ("q95", 0.95),
    ("q99", 0.99),
)

RECEIVER_FILES: tuple[str, ...] = ("cps", "scf_holdout")


def default_receiver_run_dir(profile: str, scf_year: int = 2022) -> Path:
    """The run directory a profile and donor wave default to."""
    harness_dir = default_run_dir(profile, scf_year)
    return harness_dir.with_name(harness_dir.name.replace("harness", "receivers"))


def tail_ratios(
    imputed: np.ndarray,
    weights: np.ndarray,
    holdout: np.ndarray,
    holdout_weights: np.ndarray,
) -> dict[str, float]:
    """Imputed over holdout weighted quantiles, and the share above each.

    ``q99_ratio`` is the harness's tail ratio. ``share_above_q99`` is the
    weighted share of receivers given a value above the holdout's 99th
    percentile; 0.01 reproduces the holdout's top.
    """
    levels = np.array([level for _, level in QUANTILES])
    imputed_q = metrics._weighted_quantile(imputed, weights, levels)
    holdout_q = metrics._weighted_quantile(holdout, holdout_weights, levels)
    scores: dict[str, float] = {}
    for (name, _), i_q, h_q in zip(QUANTILES, imputed_q, holdout_q, strict=True):
        scores[f"{name}_ratio"] = float(i_q / h_q) if h_q != 0 else np.nan
        scores[f"share_above_{name}"] = float(
            np.dot(weights, imputed > h_q) / weights.sum()
        )
    return scores


def income_comparison(
    receiver_income: np.ndarray,
    receiver_weights: np.ndarray,
    scf_income: np.ndarray,
    scf_weights: np.ndarray,
) -> dict[str, float]:
    """The CPS receivers' income distribution against the full SCF sample's.

    For each level: the ratio of the two weighted percentiles, and the weighted
    share of receivers above the SCF's percentile (which equals one minus the
    level when the two distributions agree there).
    """
    levels = np.array([level for _, level in INCOME_LEVELS])
    receiver_q = metrics._weighted_quantile(receiver_income, receiver_weights, levels)
    scf_q = metrics._weighted_quantile(scf_income, scf_weights, levels)
    stats: dict[str, float] = {}
    for (name, _), r_q, s_q in zip(INCOME_LEVELS, receiver_q, scf_q, strict=True):
        stats[f"income_{name}_ratio"] = float(r_q / s_q)
        stats[f"share_above_scf_income_{name}"] = float(
            np.dot(receiver_weights, receiver_income > s_q) / receiver_weights.sum()
        )
    return stats


def run_receiver_check(
    *,
    out: Path | None = None,
    methods: list[str] | None = None,
    n_seeds: int = 10,
    max_receiver_rows: int = 20_000,
    profile: str = "minimal",
    scf_year: int = 2022,
    holdout_copies: int = HOLDOUT_COPIES,
) -> int:
    """Impute onto CPS receivers and onto SCF holdout receivers from one fit.

    Args:
        out: Run directory (default: see :func:`default_receiver_run_dir`).
        methods: Registry keys to run (default :data:`DEFAULT_METHODS`).
        n_seeds: Number of SCF donor/holdout splits, as in ``imp harness``.
        max_receiver_rows: Cap on the CPS receiver sample, as in ``imp harness``.
        profile: ``"minimal"`` or ``"populace-scale"``.
        scf_year: Donor SCF wave.
        holdout_copies: Times each holdout household appears as a receiver.

    Returns:
        Process exit code (``0`` if rows were written).
    """
    from imputation_paper.data.cps import load_cps_households
    from imputation_paper.data.scf import load_scf

    if profile not in PROFILE_RECEIVER_YEARS:
        raise SystemExit(
            f"Unknown profile {profile!r}; expected one of "
            f"{sorted(PROFILE_RECEIVER_YEARS)}."
        )
    if out is None:
        out = default_receiver_run_dir(profile, scf_year)
    requested = list(methods) if methods is not None else list(DEFAULT_METHODS)
    unknown = [key for key in requested if key not in method_registry.REGISTRY]
    if unknown:
        raise SystemExit(
            f"Unknown method key(s) {unknown}; registered: "
            f"{sorted(method_registry.REGISTRY)}."
        )

    # The same inputs, in the same order, as ``run_harness``.
    receiver_years = PROFILE_RECEIVER_YEARS[profile]
    scf = load_scf(scf_year, profile=profile)
    receiver_full = load_cps_households(receiver_years, profile=profile)
    shared = [p for p in scf.predictors if p in receiver_full.columns]
    targets = list(scf.targets)
    if len(receiver_full) > max_receiver_rows:
        receiver = receiver_full.sample(
            n=max_receiver_rows, random_state=0
        ).reset_index(drop=True)
    else:
        receiver = receiver_full.reset_index(drop=True)
    receiver_weights = receiver["household_weight"].to_numpy(dtype=np.float64)

    rows: list[dict[str, object]] = []
    for seed in range(n_seeds):
        split = split_frame(scf.frame, seed=seed)
        holdout_weights = split.test[scf.weight_column].to_numpy(dtype=np.float64)
        scf_receiver = pd.concat([split.test] * holdout_copies, ignore_index=True)
        scf_receiver_weights = np.tile(holdout_weights, holdout_copies)
        for key in requested:
            fit = method_registry.get_method(key).constructor()
            predict = fit(split.train, shared, targets, scf.weight_column, seed=seed)
            # The first draw is the harness's own; the second uses the same fit.
            imputed = {
                "cps": (predict(receiver.loc[:, shared]), receiver_weights),
                "scf_holdout": (
                    predict(scf_receiver.loc[:, shared]),
                    scf_receiver_weights,
                ),
            }
            for receivers, (frame, weights) in imputed.items():
                for target in targets:
                    scores = tail_ratios(
                        frame[target].to_numpy(dtype=np.float64),
                        weights,
                        split.test[target].to_numpy(dtype=np.float64),
                        holdout_weights,
                    )
                    rows.extend(
                        {
                            "method": key,
                            "seed": seed,
                            "receivers": receivers,
                            "target": target,
                            "metric": metric,
                            "value": value,
                        }
                        for metric, value in scores.items()
                    )
            print(f"  done receiver-check/{key}/seed={seed}", flush=True)

    income = income_comparison(
        receiver[INCOME_COLUMN].to_numpy(dtype=np.float64),
        receiver_weights,
        scf.frame[INCOME_COLUMN].to_numpy(dtype=np.float64),
        scf.frame[scf.weight_column].to_numpy(dtype=np.float64),
    )

    out.mkdir(parents=True, exist_ok=True)
    long_path = out / "receivers_long.csv"
    with long_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["method", "seed", "receivers", "target", "metric", "value"],
        )
        writer.writeheader()
        writer.writerows(rows)
    income_path = out / "receiver_income.csv"
    with income_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["statistic", "value"])
        writer.writeheader()
        writer.writerows(
            {"statistic": name, "value": value} for name, value in income.items()
        )
    manifest = {
        "experiment": "scf_to_cps_receiver_check",
        "profile": profile,
        "scf_year": scf_year,
        "receiver_asec_years": list(receiver_years),
        "shared_predictors": shared,
        "targets": targets,
        "receiver_files": list(RECEIVER_FILES),
        "cps_receiver_rows": int(len(receiver)),
        "scf_holdout_copies": holdout_copies,
        "scf_holdout_rows_first_split": int(len(split_frame(scf.frame, seed=0).test)),
        "donor_rows": int(len(scf.frame)),
        "seeds": list(range(n_seeds)),
        "methods_requested": requested,
        "income_column": INCOME_COLUMN,
        "donor_input_provenance": dict(scf.provenance),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"imp receiver-check -- seeds={n_seeds}, CPS receiver rows={len(receiver)}")
    print(f"  wrote {long_path} ({len(rows)} rows)")
    print(f"  wrote {income_path}")
    return 0 if rows else 1
