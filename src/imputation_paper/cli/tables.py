"""``imp tables``: curate run summaries into the manuscript's LaTeX tables.

Reads the committed run directories under ``runs/`` and writes the tables the
paper ``\\input``s from ``paper/tables/``. Everything here is a pure
aggregation of ``metrics_long.csv`` / ``harness_long.csv`` -- no number enters
the manuscript any other way. Missing runs are reported and their tables
skipped, never silently faked.

**Arms added later.** A method added to the surface after a task's first
sweep is run into ``runs/<name>-added-arms/`` rather than appended to the
committed run, which stays as it was written. Every table reads the two
directories together (:func:`_read_long`). An added-arms run also re-runs
methods the first sweep ran; rows the two directories share must be
identical, so a table is only written when the added arms saw the same data,
the same splits and the same environment as the original sweep.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Display order and names. The reference floor row leads the harness table.
METHOD_ORDER: tuple[tuple[str, str], ...] = (
    ("scf_sample_reference", "SCF sample (floor)"),
    # Registry keys keep the legacy populace_* spelling (they are recorded in
    # the committed run artifacts); display labels carry the current name.
    ("populace_fit", "microcosm-fit"),
    ("populace_fit_unweighted", r"\quad -- unweighted"),
    # A diagnostic variant, not an ablation: it appears only in the table
    # on the one-off resample, which reads its own run directories.
    ("populace_fit_per_tree", r"\quad -- weights sampled in each tree"),
    ("populace_fit_unchained", r"\quad -- unchained"),
    ("populace_fit_ungated", r"\quad -- ungated"),
    ("populace_fit_ungated_unchained", r"\quad -- ungated, unchained"),
    ("populace_fit_derived", r"\quad -- net worth derived"),
    ("populace_fit_unchained_derived", r"\quad -- unchained, net worth derived"),
    # `plain_qrf` and `microimpute_qrf` are one estimator under two registry
    # keys: microimpute's QRF as shipped. It is a baseline, not a knockout of
    # the candidate (it chains its targets and draws through its own sampler),
    # so it carries the baseline label and is not indented as an ablation.
    ("plain_qrf", "QRF (microimpute)"),
    ("microimpute_qrf", "QRF (microimpute)"),
    ("microimpute_ols", "OLS"),
    ("microimpute_quantreg", "Quantile regression"),
    ("statmatch_hotdeck", "NND hot deck"),
    ("statmatch_rand_hotdeck_unweighted", "Random hot deck"),
    ("statmatch_rand_hotdeck", "Weighted random hot deck"),
    ("statmatch_constrained_hotdeck", "Constrained hot deck"),
    # A diagnostic variant: it appears only in the conditional-fit tables,
    # whose added-arms runs include it.
    ("statmatch_constrained_hotdeck_two_uses", r"\quad -- two uses per donor"),
    ("weighted_marginal", "Weighted marginal draw"),
)
_DISPLAY = dict(METHOD_ORDER)

#: Displayed columns of the SCF wealth table: ``(target, metric, header)``.
SCF_WEALTH_COLUMNS: list[tuple[str, str, str]] = [
    ("debt", "pinball_loss", "Debt pinball"),
    ("debt", "wasserstein1", "Debt $W_1$"),
    ("debt", "zero_share_error", "Debt zero-share err."),
    ("networth", "pinball_loss", "Net worth pinball"),
    ("networth", "wasserstein1", "Net worth $W_1$"),
]

#: Displayed columns of both population-view tables: ``(view, metric, header)``.
HARNESS_COLUMNS: list[tuple[str, str, str]] = [
    ("scf", "energy_distance", "Energy distance"),
    ("scf", "prdc_coverage", "Coverage"),
    ("scf", "c2st_auc", "C2ST AUC"),
    ("scf", "w1_over_sd.networth", r"NW $W_1$/sd"),
    ("scf", "q99_ratio.networth", "NW q99 ratio"),
]

#: Suffix of the run directory that holds a task's arms added after its first
#: sweep: ``runs/scf-wealth-added-arms`` sits beside ``runs/scf-wealth``.
ADDED_ARMS_SUFFIX = "-added-arms"

#: Suffix of the run directory that holds the per-tree sampling variant of a
#: conditional-fit run, with the estimator rerun as its control.
PER_TREE_SUFFIX = "-per-tree"

#: Rows of the table on the one-off resample: the estimator, its unweighted
#: ablation, the per-tree variant, and the method with the lowest classifier
#: AUC, for scale.
RESAMPLE_ROWS: tuple[str, ...] = (
    "populace_fit",
    "populace_fit_unweighted",
    "populace_fit_per_tree",
    "statmatch_constrained_hotdeck",
)

#: Replication waves whose tables are written next to the paper's when their
#: runs exist: ``(run-directory suffix, table-file suffix, donor label)``.
REPLICATION_WAVES: tuple[tuple[str, str, str], ...] = (
    ("-2025", "_2025", "SCF 2025 donor"),
)

#: Metrics where lower is better (used for bolding the best value).
#: fragility_kappa5 is deliberately absent: its target is the *truth's* own
#: exposure, not zero -- too low means the method never generates realistic
#: tails (OLS), too high means landmines. Best = closest to truth.
_LOWER_BETTER = {
    "pinball_loss",
    "wasserstein1",
    "within_group_wasserstein1",
    "zero_share_error",
    "energy_distance",
}

#: The within-survey conditional-fit tables: ``(run directory, table file,
#: targets as (column, label), divisor of the within-group distance)``. The
#: SCF distances are printed in thousands of dollars so the six columns fit a
#: landscape page; the tables' notes state the unit.
CONDITIONAL_FIT_TABLES: tuple[
    tuple[str, str, tuple[tuple[str, str], ...], float], ...
] = (
    (
        "conditional-fit-scf-wealth",
        "conditional_fit_scf_wealth.tex",
        (("networth", "Net worth"), ("debt", "Debt")),
        1000.0,
    ),
    (
        "conditional-fit-scf-wealth-2025",
        "conditional_fit_scf_wealth_2025.tex",
        (("networth", "Net worth"), ("debt", "Debt")),
        1000.0,
    ),
    (
        "conditional-fit-cps-components",
        "conditional_fit_cps_components.tex",
        (("interest_income", "Interest"), ("dividend_income", "Dividends")),
        1.0,
    ),
)


def _fmt(value: float) -> str:
    """Format a metric value for a table cell at sensible precision."""
    if not np.isfinite(value):
        return "--"
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 1:
        return f"{value:,.2f}"
    return f"{value:.3f}"


def _cell(mean: float, sd: float, *, bold: bool = False) -> str:
    """A ``mean (sd)`` cell, optionally bolding the mean."""
    body = _fmt(mean)
    if bold:
        body = rf"\textbf{{{body}}}"
    return f"{body} ({_fmt(sd)})"


#: Excluded from display: `microimpute_qrf` is the identical estimator and
#: configuration as `plain_qrf` (one implementation under two registry
#: keys); showing both would duplicate a row.
_DISPLAY_EXCLUDE = {"microimpute_qrf"}

#: Arms that coincide with another arm on the OpenML suite, whose tasks have
#: one target and uniform weights. An unchained arm is its chained arm when
#: there is nothing to chain on, and the random hot deck is the weighted
#: random one when every donor weight is equal. The OpenML table prints one
#: arm of each pair, so a pair of identical rows does not share a rank.
_OPENML_TWINS: dict[str, str] = {
    "populace_fit_unchained": "populace_fit",
    "populace_fit_ungated_unchained": "populace_fit_ungated",
    "statmatch_rand_hotdeck_unweighted": "statmatch_rand_hotdeck",
}

#: Columns of the ablations table: the candidate with one or two of its
#: design choices knocked out, and nothing else changed.
_ABLATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("populace_fit_unweighted", r"$\Delta$ unweighted"),
    ("populace_fit_unchained", r"$\Delta$ unchained"),
    ("populace_fit_ungated", r"$\Delta$ ungated"),
    ("populace_fit_ungated_unchained", r"$\Delta$ ungated, unchained"),
)


def _ordered_methods(present: set[str]) -> list[str]:
    """Registry-ordered subset of methods present in a summary."""
    present = present - _DISPLAY_EXCLUDE
    ordered = [key for key, _ in METHOD_ORDER if key in present]
    ordered += sorted(present - set(ordered))  # future-proof: never drop rows
    return ordered


def _pivot(summary: pd.DataFrame) -> pd.DataFrame:
    """Index (method) x columns (target, metric) frame of (mean, sd) tuples."""
    frame = summary.copy()
    frame["cell"] = list(zip(frame["mean"], frame["sd"], strict=True))
    return frame.pivot_table(
        index="method",
        columns=["target", "metric"],
        values="cell",
        aggfunc="first",
    )


def _tabular(
    summary: pd.DataFrame,
    columns: list[tuple[str, str, str]],
    caption_note: str,
) -> str:
    """Render a methods-by-metrics tabular from a run summary.

    Args:
        summary: A ``summary.csv``/``harness_summary.csv`` frame
            (method/target/metric/mean/sd).
        columns: ``(target, metric, header)`` column spec, in order.
        caption_note: One-line generated-by comment embedded in the file.
    """
    pivot = _pivot(summary)
    methods = _ordered_methods(set(pivot.index))

    best: dict[tuple[str, str], float] = {}
    for target, metric, _ in columns:
        if (target, metric) not in pivot.columns:
            continue
        series = pivot[(target, metric)].dropna()
        # The floor row is a reference, not a contender; exclude it from "best".
        contenders = series[series.index != "scf_sample_reference"]
        if contenders.empty:
            continue
        means = contenders.map(lambda cell: cell[0])
        if metric == "total_ratio":
            # Several methods sit within noise of 1; the column is there to
            # show the ones far from it, so it is not ranked.
            continue
        if metric.startswith(("q90_ratio", "q99_ratio")):
            # Tail ratios target 1 (candidate tail = holdout tail).
            target_metric_best = means.loc[(means - 1.0).abs().idxmin()]
        elif metric.startswith("w1_over_sd"):
            target_metric_best = means.min()
        elif metric in ("c2st_auc", "conditional_auc"):
            # Indistinguishability is the target: best is closest to 0.5,
            # not the extremum.
            target_metric_best = means.loc[(means - 0.5).abs().idxmin()]
        elif metric == "fragility_kappa5":
            # The reference exposure is the truth's own fragility: too low
            # means missing tails, too high means landmines.
            truth_key = (target, "fragility_kappa5_truth")
            if truth_key not in pivot.columns:
                continue
            truth_mean = float(
                pivot[truth_key].dropna().map(lambda cell: cell[0]).mean()
            )
            target_metric_best = means.loc[(means - truth_mean).abs().idxmin()]
        elif metric.endswith(("_truth", "_null")):
            # Reference columns are never bolded.
            continue
        elif metric in _LOWER_BETTER:
            target_metric_best = means.min()
        else:
            target_metric_best = means.max()
        best[(target, metric)] = float(target_metric_best)

    header = " & ".join(["Method", *(h for _, _, h in columns)])
    lines = [
        f"% Generated by `imp tables` -- do not edit by hand. {caption_note}",
        rf"\begin{{tabular}}{{l{'r' * len(columns)}}}",
        r"\hline",
        header + r" \\",
        r"\hline",
    ]
    for method in methods:
        cells = []
        for target, metric, _ in columns:
            key = (target, metric)
            if key not in pivot.columns or pd.isna(pivot.loc[method].get(key)):
                cells.append("--")
                continue
            mean, sd = pivot.loc[method, key]
            is_best = (
                key in best
                and method != "scf_sample_reference"
                and np.isclose(mean, best[key])
            )
            cells.append(_cell(mean, sd, bold=is_best))
        lines.append(" & ".join([_DISPLAY.get(method, method), *cells]) + r" \\")
        if method == "scf_sample_reference":
            lines.append(r"\hline")
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


def _load_summary(run_dir: Path, filename: str) -> pd.DataFrame | None:
    path = run_dir / filename
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    return None if frame.empty else frame


def _read_long(
    run_dir: Path, filename: str, suffix: str = ADDED_ARMS_SUFFIX
) -> pd.DataFrame | None:
    """A run's long file, with the rows of its added-arms directory merged in.

    ``suffix`` names the directory to merge: by default the run's added arms.

    Returns ``None`` when the run itself has no (or an empty) long file. The
    added-arms directory is optional. Where it exists:

    * a row it shares with the run (same method, seed, target or view, and
      metric) must carry the identical value, and is kept once. The shared
      rows are the methods re-run as controls, so a mismatch means the added
      arms were not run on the same data, splits and environment;
    * every method it adds must cover exactly the run's seeds, so no row of a
      table averages over a different set of splits.

    Raises:
        ValueError: On a shared row with two values, or an added method whose
            seeds differ from the run's.
    """
    path = run_dir / filename
    if not path.exists():
        return None
    long = pd.read_csv(path)
    if long.empty:
        return None
    added_path = run_dir.with_name(run_dir.name + suffix) / filename
    if not added_path.exists():
        return long
    added = pd.read_csv(added_path)
    keys = [column for column in long.columns if column != "value"]

    both = long.merge(added, on=keys, suffixes=("", "_added"))
    differs = both[both["value"] != both["value_added"]]
    if not differs.empty:
        raise ValueError(
            f"{added_path} disagrees with {path} on {len(differs)} shared row(s), "
            f"for method(s) {sorted(differs['method'].unique())}: the added arms "
            "were not run on the same data, splits and environment."
        )
    seeds = set(long["seed"])
    for method, rows in added.groupby("method"):
        if set(rows["seed"]) != seeds:
            raise ValueError(
                f"{added_path}: {method!r} covers seeds {sorted(set(rows['seed']))}, "
                f"not the run's {sorted(seeds)}."
            )
    return pd.concat([long, added], ignore_index=True).drop_duplicates(
        subset=keys, ignore_index=True
    )


def _long_to_summary(run_dir: Path, filename: str, unit: str) -> pd.DataFrame | None:
    """Aggregate a long file directly (so tables never require `imp figures`)."""
    long = _read_long(run_dir, filename)
    if long is None:
        return None
    return (
        long.groupby(["method", unit, "metric"], as_index=False)["value"]
        .agg(mean="mean", sd="std")
        .fillna({"sd": 0.0})
        .rename(columns={unit: "target"})
    )


def _openml_table(runs_dir: Path, out_dir: Path, written: list[str]) -> None:
    """Wasserstein-1 by method across the six OpenML datasets, plus mean rank."""
    frames = []
    for run in sorted(runs_dir.glob("openml-*")):
        if run.name.endswith(ADDED_ARMS_SUFFIX):
            continue  # read with its run, not as a dataset of its own
        summary = _long_to_summary(run, "metrics_long.csv", "target")
        if summary is None:
            continue
        w1 = summary[summary["metric"] == "wasserstein1"].copy()
        w1["dataset"] = run.name.removeprefix("openml-")
        frames.append(w1)
    if not frames:
        print("  openml: no runs found; table skipped")
        return
    table = pd.concat(frames, ignore_index=True)
    pivot = table.pivot_table(index="method", columns="dataset", values="mean")
    # Rank only the rows the table shows. A row hidden as a duplicate would
    # otherwise take a rank of its own and push every method below it down one
    # place, so the printed ranks would run past the number of printed rows.
    methods = _ordered_methods(set(pivot.index))
    # Some arms are another arm on these tasks (see _OPENML_TWINS). Print the
    # twin only, after checking that the two rows really are the same.
    for duplicate, twin in _OPENML_TWINS.items():
        if (
            duplicate in methods
            and twin in methods
            and pivot.loc[duplicate].equals(pivot.loc[twin])
        ):
            methods.remove(duplicate)
    pivot = pivot.loc[methods]
    ranks = pivot.rank(axis=0)  # lower W1 = better rank
    pivot["mean_rank"] = ranks.mean(axis=1)

    datasets = [c for c in pivot.columns if c != "mean_rank"]
    lines = [
        "% Generated by `imp tables` -- do not edit by hand. "
        "Wasserstein-1 to donor, mean over 10 paired seeds; lower is better.",
        rf"\begin{{tabular}}{{l{'r' * (len(datasets) + 1)}}}",
        r"\hline",
        " & ".join(
            [
                "Method",
                *(d.replace("_", r"\_") for d in datasets),
                "Mean rank",
            ]
        )
        + r" \\",
        r"\hline",
    ]
    best_rank = pivot["mean_rank"].min()
    for method in methods:
        row = pivot.loc[method]
        cells = [_fmt(row[d]) for d in datasets]
        rank = f"{row['mean_rank']:.2f}"
        if np.isclose(row["mean_rank"], best_rank):
            rank = rf"\textbf{{{rank}}}"
        lines.append(" & ".join([_DISPLAY.get(method, method), *cells, rank]) + r" \\")
    lines += [r"\hline", r"\end{tabular}", ""]
    (out_dir / "openml.tex").write_text("\n".join(lines))
    written.append("openml.tex")


def _ablation_table(runs_dir: Path, out_dir: Path, written: list[str]) -> None:
    """Paired-seed deltas from the candidate, per task and metric.

    One column per knockout in :data:`_ABLATION_COLUMNS` that the runs hold:
    weights off, chaining off, gates off, gates and chaining off. Each is the
    candidate with only that changed, on the same splits, so a positive delta
    on a lower-is-better metric means the knocked-out design choice was
    contributing. Baselines are not here: they differ from the candidate in
    more than one respect, and their rows are in the tasks' own tables.
    """
    metrics = ("pinball_loss", "wasserstein1", "zero_share_error")
    rows = []
    for run_name in ("scf-wealth", "cps-components"):
        long = _read_long(runs_dir / run_name, "metrics_long.csv")
        if long is None:
            continue
        base = long[long["method"] == "populace_fit"].set_index(
            ["seed", "target", "metric"]
        )["value"]
        for ablation, _ in _ABLATION_COLUMNS:
            abl = long[long["method"] == ablation].set_index(
                ["seed", "target", "metric"]
            )["value"]
            delta = (abl - base).dropna()
            for (target, metric), values in delta.groupby(
                [delta.index.get_level_values(1), delta.index.get_level_values(2)]
            ):
                if metric not in metrics:
                    continue
                rows.append(
                    {
                        "task": run_name,
                        "target": target,
                        "metric": metric,
                        "ablation": ablation,
                        "delta_mean": float(values.mean()),
                        "delta_sd": float(values.std(ddof=1))
                        if len(values) > 1
                        else 0.0,
                    }
                )
    if not rows:
        print("  ablations: no runs found; table skipped")
        return
    table = pd.DataFrame(rows)
    columns = [
        (key, header)
        for key, header in _ABLATION_COLUMNS
        if key in set(table["ablation"])
    ]
    pivot = table.pivot_table(
        index=["task", "target", "metric"],
        columns="ablation",
        values=["delta_mean", "delta_sd"],
    )
    lines = [
        "% Generated by `imp tables` -- do not edit by hand. Ablation minus "
        "candidate, paired-seed delta as mean (sd); positive = ablation worse "
        "(lower-is-better metrics).",
        rf"\begin{{tabular}}{{lll{'r' * len(columns)}}}",
        r"\hline",
        " & ".join(["Task", "Target", "Metric", *(header for _, header in columns)])
        + r" \\",
        r"\hline",
    ]
    for (task, target, metric), row in pivot.iterrows():
        cells = [
            _cell(row[("delta_mean", key)], row[("delta_sd", key)])
            if pd.notna(row.get(("delta_mean", key)))
            else "--"
            for key, _ in columns
        ]
        lines.append(
            " & ".join(
                [
                    task.replace("-", " "),
                    target.replace("_", r"\_"),
                    metric.replace("_", r"\_"),
                    *cells,
                ]
            )
            + r" \\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    (out_dir / "ablations.tex").write_text("\n".join(lines))
    written.append("ablations.tex")


#: The gate check (``imp gate-check``) at production scale: one panel per
#: donor wave. Rows are the arms of that command, under these labels.
GATE_PANELS: tuple[tuple[str, str], ...] = (
    ("gates.tex", "scf-to-cps-gates-scale"),
    ("gates_2025.tex", "scf-to-cps-gates-scale-2025"),
)
GATE_ROWS: tuple[tuple[str, str], ...] = (
    ("populace_fit", "microcosm-fit"),
    ("populace_fit_converging_gate", r"\quad -- gates that converge"),
    ("populace_fit_unweighted", r"\quad -- unweighted"),
    (
        "populace_fit_unweighted_converging_gate",
        r"\quad -- unweighted, gates that converge",
    ),
    ("populace_fit_unchained", r"\quad -- unchained"),
    ("populace_fit_derived", r"\quad -- net worth derived"),
)


def _gate_tables(runs_dir: Path, out_dir: Path, written: list[str]) -> None:
    """The estimator's net-worth sign gate at production scale.

    Columns: the classifier AUC, the weighted share of receivers given negative
    net worth ("Negative share"), and the number of donor splits on which the
    net-worth gate's training loss rose ("Loss rose"). The first row gives the
    holdout's own share. Nothing is bold: the table describes one failure and
    does not rank methods.
    """
    for out_name, run_name in GATE_PANELS:
        path = runs_dir / run_name / "gates_long.csv"
        if not path.exists():
            print(f"  {run_name}: no run found; table skipped")
            continue
        long = pd.read_csv(path)
        n_seeds = long["seed"].nunique()
        wide = long.pivot_table(
            index=["method", "seed"], columns="metric", values="value"
        )
        holdout = wide.loc["populace_fit", "holdout_negative_share.networth"]
        lines = [
            "% Generated by `imp tables` -- do not edit by hand. The net-worth "
            f"sign gate in the SCF->CPS experiment ({run_name}), mean (sd) over "
            f"{n_seeds} donor splits.",
            r"\begin{tabular}{lrrr}",
            r"\hline",
            r"Method & Classifier AUC & Negative share & Loss rose \\",
            r"\hline",
            f"SCF holdout & -- & {_cell(holdout.mean(), holdout.std())} & -- " + r"\\",
            r"\hline",
        ]
        for key, label in GATE_ROWS:
            if key not in wide.index.get_level_values("method"):
                continue
            arm = wide.loc[key]
            rose = arm.get("gate_loss_rose.networth")
            count = (
                "--"
                if rose is None or rose.isna().all()
                else f"{int(rose.sum())} of {n_seeds}"
            )
            lines.append(
                " & ".join(
                    [
                        label,
                        _cell(arm["c2st_auc"].mean(), arm["c2st_auc"].std()),
                        _cell(
                            arm["negative_share.networth"].mean(),
                            arm["negative_share.networth"].std(),
                        ),
                        count,
                    ]
                )
                + r" \\"
            )
        lines += [r"\hline", r"\end{tabular}", ""]
        (out_dir / out_name).write_text("\n".join(lines))
        written.append(out_name)


def _replication_wave_tables(runs_dir: Path, out_dir: Path, written: list[str]) -> None:
    """The three SCF tables again, for each replication wave that has runs.

    Same columns, same aggregation, same bolding as the paper's tables; only
    the donor wave differs. A wave with no runs is skipped without comment, so
    a checkout that holds only the paper's runs prints what it always did.
    """
    for run_suffix, file_suffix, donor in REPLICATION_WAVES:
        scf = _long_to_summary(
            runs_dir / f"scf-wealth{run_suffix}", "metrics_long.csv", "target"
        )
        if scf is not None:
            name = f"scf_wealth{file_suffix}.tex"
            (out_dir / name).write_text(
                _tabular(
                    scf,
                    SCF_WEALTH_COLUMNS,
                    f"SCF wealth task, {donor}, mean (sd) over 10 paired seeds.",
                )
            )
            written.append(name)
        for run_name, stem, note in (
            (
                "scf-to-cps-harness",
                "harness",
                "Minimal profile: 6 shared predictors, 2 targets, ASEC 2025 receiver.",
            ),
            (
                "scf-to-cps-harness-scale",
                "harness_scale",
                "Production-scale profile: 10 shared predictors, 4 chained targets, "
                "pooled ASEC 2023-2025 receiver.",
            ),
        ):
            harness = _long_to_summary(
                runs_dir / f"{run_name}{run_suffix}", "harness_long.csv", "view"
            )
            if harness is None:
                continue
            name = f"{stem}{file_suffix}.tex"
            (out_dir / name).write_text(
                _tabular(
                    harness,
                    HARNESS_COLUMNS,
                    f"SCF->CPS population view vs held-out SCF, {donor}, mean "
                    f"(sd) over 10 donor splits. AUC of 0.5 is "
                    f"indistinguishable; q99 ratio of 1 is a perfect tail. {note}",
                )
            )
            written.append(name)


#: The receiver check (``imp receiver-check``): one panel per donor wave, each
#: read from the two profiles' run directories.
RECEIVER_PANELS: tuple[tuple[str, str], ...] = (
    ("receivers.tex", ""),
    ("receivers_2025.tex", "-2025"),
)
RECEIVER_PROFILES: tuple[tuple[str, str], ...] = (
    ("scf-to-cps-receivers", "Minimal profile"),
    ("scf-to-cps-receivers-scale", "Production scale"),
)
RECEIVER_FILES: tuple[tuple[str, str], ...] = (
    ("cps", r"\cps{} receivers"),
    ("scf_holdout", r"\scf{} receivers"),
)


def _receiver_tables(runs_dir: Path, out_dir: Path, written: list[str]) -> None:
    """The net-worth q99 ratio under CPS receivers and under SCF receivers.

    One row per method and one pair of columns per profile. Nothing is bold:
    the table compares two receiver files and does not rank methods.
    """
    for out_name, suffix in RECEIVER_PANELS:
        cells: dict[tuple[str, str, str], tuple[float, float]] = {}
        seeds: set[int] = set()
        for run_name, _ in RECEIVER_PROFILES:
            path = runs_dir / f"{run_name}{suffix}" / "receivers_long.csv"
            if not path.exists():
                continue
            long = pd.read_csv(path)
            long = long[
                (long["target"] == "networth") & (long["metric"] == "q99_ratio")
            ]
            seeds |= set(long["seed"])
            summary = long.groupby(["method", "receivers"])["value"].agg(
                ["mean", "std"]
            )
            for (method, receivers), row in summary.iterrows():
                cells[(run_name, receivers, method)] = (row["mean"], row["std"])
        if not cells:
            print(f"  scf-to-cps-receivers{suffix}: no run found; table skipped")
            continue
        methods = _ordered_methods({method for _, _, method in cells})
        groups = " & ".join(
            rf"\multicolumn{{{len(RECEIVER_FILES)}}}{{c}}{{{label}}}"
            for _, label in RECEIVER_PROFILES
        )
        header = " & ".join(
            [
                "Method",
                *(label for _ in RECEIVER_PROFILES for _, label in RECEIVER_FILES),
            ]
        )
        lines = [
            "% Generated by `imp tables` -- do not edit by hand. Net-worth q99 "
            "ratio (imputed over the SCF holdout's) with the experiment's CPS "
            "receivers and with the SCF holdout households as receivers, same "
            f"fits, mean (sd) over {len(seeds)} donor splits.",
            rf"\begin{{tabular}}{{l{'r' * len(RECEIVER_PROFILES) * len(RECEIVER_FILES)}}}",
            r"\hline",
            " & " + groups + r" \\",
            header + r" \\",
            r"\hline",
        ]
        for method in methods:
            row = []
            for run_name, _ in RECEIVER_PROFILES:
                for receivers, _ in RECEIVER_FILES:
                    cell = cells.get((run_name, receivers, method))
                    row.append("--" if cell is None else _cell(*cell))
            lines.append(" & ".join([_DISPLAY.get(method, method), *row]) + r" \\")
        lines += [r"\hline", r"\end{tabular}", ""]
        (out_dir / out_name).write_text("\n".join(lines))
        written.append(out_name)


def _conditional_fit_tables(runs_dir: Path, out_dir: Path, written: list[str]) -> None:
    """One table per survey task from the ``imp conditional-fit`` runs.

    Columns: the paired classifier AUC over all targets and its label-swap
    null, then for each target the Wasserstein-1 distance between imputed and
    true values within groups of receivers and the imputed total as a multiple
    of the full sample's.
    """
    from imputation_paper.cli.conditional import JOINT

    for run_name, out_name, targets, divisor in CONDITIONAL_FIT_TABLES:
        long = _read_long(runs_dir / run_name, "metrics_long.csv")
        summary = _long_to_summary(runs_dir / run_name, "metrics_long.csv", "target")
        if long is None or summary is None:
            print(f"  {run_name}: no run found; table skipped")
            continue
        distance = summary["metric"] == "within_group_wasserstein1"
        summary.loc[distance, ["mean", "sd"]] /= divisor
        columns = [
            (JOINT, "conditional_auc", "Classifier AUC"),
            (JOINT, "conditional_auc_null", "Null AUC"),
        ]
        for column, label in targets:
            columns += [
                (column, "within_group_wasserstein1", f"{label} $W_1$ in groups"),
                (column, "total_ratio", f"{label} total"),
            ]
        (out_dir / out_name).write_text(
            _tabular(
                summary,
                columns,
                f"Conditional fit within the survey ({run_name}), mean (sd) over "
                f"{long['seed'].nunique()} paired seeds. AUC of 0.5 is "
                "indistinguishable; a total of 1 equals the full sample's.",
            )
        )
        written.append(out_name)


def _resample_tables(runs_dir: Path, out_dir: Path, written: list[str]) -> None:
    """One panel per survey task for the table on the one-off resample.

    Reads each conditional-fit run together with its per-tree directory, which
    reran the estimator as a control, and prints the rows of
    :data:`RESAMPLE_ROWS`. The merge refuses a control whose rows differ.
    """
    from imputation_paper.cli.conditional import JOINT

    for run_name, out_name, targets, divisor in CONDITIONAL_FIT_TABLES:
        run_dir = runs_dir / run_name
        if not (run_dir.with_name(run_name + PER_TREE_SUFFIX)).exists():
            print(f"  {run_name}{PER_TREE_SUFFIX}: no run found; panel skipped")
            continue
        long = _read_long(run_dir, "metrics_long.csv", suffix=PER_TREE_SUFFIX)
        if long is None:
            print(f"  {run_name}: no run found; panel skipped")
            continue
        long = long[long["method"].isin(RESAMPLE_ROWS)]
        summary = (
            long.groupby(["method", "target", "metric"], as_index=False)["value"]
            .agg(mean="mean", sd="std")
            .fillna({"sd": 0.0})
        )
        distance = summary["metric"] == "within_group_wasserstein1"
        summary.loc[distance, ["mean", "sd"]] /= divisor
        columns = [(JOINT, "conditional_auc", "Classifier AUC")]
        for column, label in targets:
            columns += [
                (column, "within_group_wasserstein1", f"{label} $W_1$ in groups"),
                (column, "total_ratio", f"{label} total"),
            ]
        panel = out_name.replace("conditional_fit_", "resample_")
        (out_dir / panel).write_text(
            _tabular(
                summary,
                columns,
                f"The estimator with weights sampled in each tree ({run_name} and "
                f"its{PER_TREE_SUFFIX} directory), mean (sd) over "
                f"{long['seed'].nunique()} paired seeds.",
            )
        )
        written.append(panel)


def make_tables(
    runs_dir: Path = Path("runs"), out_dir: Path = Path("paper/tables")
) -> int:
    """Write the manuscript's tables from the run directories.

    Returns:
        Process exit code (``0`` if at least one table was written).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    scf = _long_to_summary(runs_dir / "scf-wealth", "metrics_long.csv", "target")
    if scf is not None:
        (out_dir / "scf_wealth.tex").write_text(
            _tabular(
                scf,
                SCF_WEALTH_COLUMNS,
                "SCF wealth task, mean (sd) over 10 paired seeds.",
            )
        )
        written.append("scf_wealth.tex")
    else:
        print("  scf-wealth: no run found; table skipped")

    cps = _long_to_summary(runs_dir / "cps-components", "metrics_long.csv", "target")
    if cps is not None:
        # One panel per component. At the journal's 10 pt float font the two
        # side by side are wider than a landscape page; one above the other
        # they fit a portrait page.
        for stem, target, label in (
            ("cps_components_interest", "interest_income", "interest"),
            ("cps_components_dividends", "dividend_income", "dividend"),
        ):
            (out_dir / f"{stem}.tex").write_text(
                _tabular(
                    cps,
                    [
                        (target, "pinball_loss", "Pinball loss"),
                        (target, "wasserstein1", "$W_1$"),
                        (target, "zero_share_error", "Zero-share error"),
                    ],
                    f"CPS zero-inflated components, {label} income, mean (sd) "
                    "over 10 paired seeds.",
                )
            )
            written.append(f"{stem}.tex")
        (out_dir / "fragility.tex").write_text(
            _tabular(
                cps,
                [
                    ("interest_income", "fragility_kappa5", "Interest fragility"),
                    (
                        "interest_income",
                        "fragility_kappa5_truth",
                        "(truth)",
                    ),
                    ("dividend_income", "fragility_kappa5", "Dividend fragility"),
                    (
                        "dividend_income",
                        "fragility_kappa5_truth",
                        "(truth)",
                    ),
                ],
                "Worst-case single-record aggregate share at kappa=5.",
            )
        )
        written.append("fragility.tex")
    else:
        print("  cps-components: no run found; tables skipped")

    for run_name, out_name, note in (
        (
            "scf-to-cps-harness",
            "harness.tex",
            "Minimal profile: 6 shared predictors, 2 targets, ASEC 2025 receiver.",
        ),
        (
            "scf-to-cps-harness-scale",
            "harness_scale.tex",
            "Production-scale profile: 10 shared predictors, 4 chained targets, "
            "pooled ASEC 2023-2025 receiver.",
        ),
    ):
        harness = _long_to_summary(runs_dir / run_name, "harness_long.csv", "view")
        if harness is None:
            print(f"  {run_name}: no run found; table skipped")
            continue
        (out_dir / out_name).write_text(
            _tabular(
                harness,
                HARNESS_COLUMNS,
                f"SCF->CPS population view vs held-out SCF, mean (sd) over 10 "
                f"donor splits. AUC of 0.5 is indistinguishable; q99 ratio of "
                f"1 is a perfect tail. {note}",
            )
        )
        written.append(out_name)

    _replication_wave_tables(runs_dir, out_dir, written)
    _receiver_tables(runs_dir, out_dir, written)

    _openml_table(runs_dir, out_dir, written)
    _ablation_table(runs_dir, out_dir, written)
    _gate_tables(runs_dir, out_dir, written)
    _conditional_fit_tables(runs_dir, out_dir, written)
    _resample_tables(runs_dir, out_dir, written)

    for name in written:
        print(f"  wrote {out_dir / name}")
    return 0 if written else 1
