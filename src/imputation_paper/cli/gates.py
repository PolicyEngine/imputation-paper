"""``imp gate-check``: do the estimator's sign gates converge in the SCF-to-CPS experiment?

The command reruns the experiment's fits (``imp harness``) for the estimator
and records, for every sign gate, whether its training loss rose over the fit
(:mod:`imputation_paper.experiments.gates`). Its arms share the donor splits,
receivers and seeds:

* ``populace_fit`` and ``populace_fit_unweighted`` -- the estimator and its
  unweighted ablation as shipped. Both fit a net-worth gate on the chained
  targets. Recording changes nothing, so their scores must equal the
  committed harness run's (a test checks that).
* ``populace_fit_converging_gate`` and
  ``populace_fit_unweighted_converging_gate`` -- the same two with gates that
  converge: weights divided by their mean (where there are weights) and
  ``l2_regularization=1``. Diagnostic variants, kept out of the method
  registry.
* ``populace_fit_unchained`` -- the registered ablation that fits each target
  on the predictors alone, so its net-worth gate is not given the components.
* ``populace_fit_derived`` -- the registered variant that computes net worth
  from its components and so fits no net-worth gate. Run only where the task
  has those components (the production-scale profile).

With ``--task`` the command checks a within-survey task instead
(:func:`run_task_gate_check`): it fits the estimator and its unweighted
ablation on the sweep's own splits and records the same losses, with no
scoring.

Each arm of the SCF-to-CPS check is scored with the harness's own scorecard. Three more things are
recorded for each arm and seed: the weighted shares of receivers given negative
and zero net worth, the same shares in the SCF holdout, and each gate's
training loss after its first and last boosting round.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from imputation_paper import methods as method_registry
from imputation_paper.cli.harness import PROFILE_RECEIVER_YEARS, default_run_dir
from imputation_paper.experiments.gates import GATE_L2, GateFit, recording_gates
from imputation_paper.experiments.holdout import split_frame
from imputation_paper.experiments.views import SurveyView, harness_scorecard

#: The target whose sign shares are recorded.
NET_WORTH = "networth"


@dataclass(frozen=True)
class Arm:
    """One arm of the gate check.

    Attributes:
        registry_key: The registered method that is fitted.
        converging: Whether its gates are made to converge.
        needs_components: Whether the arm needs net worth's components among
            the targets.
        chained: Whether the arm fits its targets in one chain. An unchained
            arm fits each target on the predictors alone.
    """

    registry_key: str
    converging: bool = False
    needs_components: bool = False
    chained: bool = True


ARMS: dict[str, Arm] = {
    "populace_fit": Arm("populace_fit"),
    "populace_fit_converging_gate": Arm("populace_fit", converging=True),
    "populace_fit_unweighted": Arm("populace_fit_unweighted"),
    "populace_fit_unweighted_converging_gate": Arm(
        "populace_fit_unweighted", converging=True
    ),
    "populace_fit_unchained": Arm("populace_fit_unchained", chained=False),
    "populace_fit_derived": Arm("populace_fit_derived", needs_components=True),
}


def default_gate_run_dir(profile: str, scf_year: int = 2022) -> Path:
    """The run directory a profile and donor wave default to."""
    harness_dir = default_run_dir(profile, scf_year)
    return harness_dir.with_name(harness_dir.name.replace("harness", "gates"))


def sign_shares(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Weighted shares of negative and zero values."""
    total = weights.sum()
    atol = method_registry.ZERO_ATOL
    return {
        "negative_share": float(weights[values < -atol].sum() / total),
        "zero_share": float(weights[np.abs(values) <= atol].sum() / total),
    }


def _gate_rows(
    records: list[GateFit], n_predictors: int, modeled: list[str], *, chained: bool
) -> dict[str, float]:
    """Per-target loss metrics from the gates one arm's fit recorded.

    A chained fit gives each gate the predictors and the targets before it, so
    the number of columns names the target. An unchained fit gives every gate
    the predictors alone, and its gates are matched to the targets in order,
    which needs every target to have a gate.
    """
    if not chained and len(records) != len(modeled):
        raise RuntimeError(
            f"The unchained arm fitted {len(records)} gates for {len(modeled)} "
            "targets, so the gates cannot be matched to targets by order."
        )
    rows: dict[str, float] = {}
    for position, record in enumerate(records):
        target = modeled[record.n_columns - n_predictors if chained else position]
        rows[f"gate_first_loss.{target}"] = record.first_loss
        rows[f"gate_last_loss.{target}"] = record.last_loss
        rows[f"gate_loss_rose.{target}"] = float(record.loss_rose)
    return rows


def run_gate_check(
    *,
    out: Path | None = None,
    arms: list[str] | None = None,
    n_seeds: int = 10,
    seeds: list[int] | None = None,
    max_receiver_rows: int = 20_000,
    profile: str = "populace-scale",
    scf_year: int = 2022,
) -> int:
    """Rerun the SCF-to-CPS fits and record whether each sign gate converged.

    Args:
        out: Run directory (default: see :func:`default_gate_run_dir`).
        arms: Keys of :data:`ARMS` to run (default: all the task allows).
        n_seeds: Number of SCF donor/holdout splits, as in ``imp harness``.
        seeds: The seeds themselves, in place of ``range(n_seeds)``.
        max_receiver_rows: Cap on the CPS receiver sample, as in ``imp harness``.
        profile: ``"minimal"`` or ``"populace-scale"``.
        scf_year: Donor SCF wave.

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
        out = default_gate_run_dir(profile, scf_year)
    requested = list(arms) if arms is not None else list(ARMS)
    unknown = [key for key in requested if key not in ARMS]
    if unknown:
        raise SystemExit(f"Unknown arm(s) {unknown}; expected some of {list(ARMS)}.")
    seed_list = list(seeds) if seeds is not None else list(range(n_seeds))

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

    components = [name for name, _ in method_registry.SCF_NET_WORTH_COMPONENTS]
    has_components = all(name in targets for name in components)
    skipped = [
        key for key in requested if ARMS[key].needs_components and not has_components
    ]
    requested = [key for key in requested if key not in skipped]

    view = SurveyView(
        name="scf",
        columns=(*shared, *targets),
        weight_column=scf.weight_column,
        target_columns=tuple(targets),
    )

    rows: list[dict[str, object]] = []
    for seed in seed_list:
        split = split_frame(scf.frame, seed=seed)
        holdouts = {"scf": split.test}
        holdout_shares = sign_shares(
            split.test[NET_WORTH].to_numpy(dtype=np.float64),
            split.test[scf.weight_column].to_numpy(dtype=np.float64),
        )
        for key in requested:
            arm = ARMS[key]
            records: list[GateFit] = []
            with recording_gates(records, converging=arm.converging):
                fit = method_registry.get_method(arm.registry_key).constructor()
                predict = fit(
                    split.train, shared, targets, scf.weight_column, seed=seed
                )
            imputed = predict(receiver.loc[:, shared])
            candidate = pd.concat(
                [
                    receiver.loc[:, [*shared, "household_weight"]],
                    imputed.set_axis(receiver.index),
                ],
                axis=1,
            )
            scores = {
                row["metric"]: row["value"]
                for row in harness_scorecard(
                    candidate, "household_weight", [view], holdouts, seed=seed
                )
            }
            shares = sign_shares(
                imputed[NET_WORTH].to_numpy(dtype=np.float64), receiver_weights
            )
            scores.update({f"{name}.{NET_WORTH}": v for name, v in shares.items()})
            scores.update(
                {f"holdout_{name}.{NET_WORTH}": v for name, v in holdout_shares.items()}
            )
            modeled = (
                [t for t in targets if t != NET_WORTH]
                if arm.needs_components
                else targets
            )
            scores.update(
                _gate_rows(records, len(shared), modeled, chained=arm.chained)
            )
            rows.extend(
                {"method": key, "seed": seed, "metric": metric, "value": value}
                for metric, value in scores.items()
            )
            print(f"  done gate-check/{key}/seed={seed}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    long_path = out / "gates_long.csv"
    with long_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["method", "seed", "metric", "value"]
        )
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "experiment": "scf_to_cps_gate_check",
        "profile": profile,
        "scf_year": scf_year,
        "receiver_asec_years": list(receiver_years),
        "shared_predictors": shared,
        "targets": targets,
        "receiver_rows_used": int(len(receiver)),
        "donor_rows": int(len(scf.frame)),
        "seeds": seed_list,
        "arms": {
            key: {
                "registry_key": ARMS[key].registry_key,
                "converging_gates": ARMS[key].converging,
            }
            for key in requested
        },
        "arms_skipped_without_components": skipped,
        "converging_gate_settings": {
            "weights": "divided by their mean",
            "l2_regularization": GATE_L2,
        },
        "gate_loss": "weighted mean negative log-probability of each donor "
        "row's own sign class, after the first and the last boosting round",
        "donor_input_provenance": dict(scf.provenance),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"imp gate-check -- seeds={seed_list}, receiver rows={len(receiver)}")
    print(f"  wrote {long_path} ({len(rows)} rows; arms: {requested})")
    return 0 if rows else 1


#: Within-survey tasks whose gates can be checked, and the two registered
#: methods that fit chained sign gates on them.
GATE_TASKS: tuple[str, ...] = ("scf_wealth", "cps_components")
TASK_METHODS: tuple[str, ...] = ("populace_fit", "populace_fit_unweighted")


def default_task_gate_run_dir(task: str, scf_year: int = 2022) -> Path:
    """The run directory a within-survey task and donor wave default to."""
    name = task.replace("_", "-") + "-gates"
    if scf_year != 2022:
        name += f"-{scf_year}"
    return Path("runs") / name


def run_task_gate_check(
    *,
    task: str,
    out: Path | None = None,
    n_seeds: int = 10,
    max_rows: int = 20_000,
    scf_year: int = 2022,
) -> int:
    """Record whether each sign gate converged on a within-survey task.

    The task, its row cap and its paired splits are the sweep's
    (``imp sweep``), so the gates checked are those behind the committed
    within-survey runs. Nothing is imputed or scored.

    Args:
        task: One of :data:`GATE_TASKS`.
        out: Run directory (default: see :func:`default_task_gate_run_dir`).
        n_seeds: Number of paired splits, as in ``imp sweep``.
        max_rows: Row cap applied before splitting, as in ``imp sweep``.
        scf_year: SCF wave for the ``scf_wealth`` task.

    Returns:
        Process exit code (``0`` if rows were written).
    """
    from imputation_paper.cli.sweep import TASK_LOADERS, _capped, _load_scf
    from imputation_paper.experiments.holdout import paired_splits

    if task not in GATE_TASKS:
        raise SystemExit(f"Unknown task {task!r}; expected one of {GATE_TASKS}.")
    if task != "scf_wealth" and scf_year != 2022:
        raise SystemExit(f"--scf-year applies only to scf_wealth, not {task!r}.")
    if out is None:
        out = default_task_gate_run_dir(task, scf_year)
    task_frame = _load_scf(scf_year) if task == "scf_wealth" else TASK_LOADERS[task]()
    frame, was_capped = _capped(task_frame.frame, max_rows)
    predictors = list(task_frame.predictors)
    targets = list(task_frame.targets)

    rows: list[dict[str, object]] = []
    for key in TASK_METHODS:
        for split in paired_splits(frame, seeds=tuple(range(n_seeds))):
            records: list[GateFit] = []
            with recording_gates(records):
                fit = method_registry.get_method(key).constructor()
                fit(
                    split.train,
                    predictors,
                    targets,
                    task_frame.weight_column,
                    seed=split.seed,
                )
            rows.extend(
                {"method": key, "seed": split.seed, "metric": metric, "value": value}
                for metric, value in _gate_rows(
                    records, len(predictors), targets, chained=True
                ).items()
            )
            print(f"  done gate-check/{task}/{key}/seed={split.seed}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    long_path = out / "gates_long.csv"
    with long_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["method", "seed", "metric", "value"]
        )
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "experiment": "within_survey_gate_check",
        "task": task,
        "scf_year": scf_year if task == "scf_wealth" else None,
        "rows_used": int(len(frame)),
        "row_cap_applied": was_capped,
        "predictors": predictors,
        "targets": targets,
        "seeds": list(range(n_seeds)),
        "methods": list(TASK_METHODS),
        "gate_loss": "weighted mean negative log-probability of each donor "
        "row's own sign class, after the first and the last boosting round",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"imp gate-check -- task={task}, seeds={n_seeds}")
    print(f"  wrote {long_path} ({len(rows)} rows)")
    return 0 if rows else 1
