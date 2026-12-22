"""``imp``: the paper's command line.

Three subcommands mirror the reproduction workflow:

* ``imp demo``    -- run the dependency-free toy pipeline end to end (CI's path).
* ``imp sweep``   -- run registered methods over a task's repeated splits and
  write ``metrics_long.csv`` under ``runs/``.
* ``imp figures`` -- aggregate a run's ``metrics_long.csv`` into the summary
  table artifacts the paper includes.

Subcommand modules are imported lazily inside :func:`main` so ``imp --help``
stays fast and the base install never imports more than it needs.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _add_scf_wave_arguments(parser: argparse.ArgumentParser, subject: str) -> None:
    """Add the SCF wave and dollar-basis options shared by sweep and harness."""
    parser.add_argument(
        "--scf-year",
        type=int,
        default=2022,
        help=f"SCF wave for {subject}: 2022 (the paper's) or 2025 (the "
        "replication wave).",
    )
    parser.add_argument(
        "--scf-dollar-year",
        type=int,
        default=None,
        help=f"Dollar basis for {subject} (default: the survey year's own "
        "dollars, whichever file the Fed currently serves).",
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``imp`` console script."""
    parser = argparse.ArgumentParser(
        prog="imp",
        description="Reproduction commands for the Microcosm imputation paper.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    demo = subcommands.add_parser(
        "demo",
        help="Run the dependency-free toy pipeline end to end.",
    )
    demo.add_argument("--seed", type=int, default=0, help="Toy-data seed.")
    demo.add_argument("--n", type=int, default=800, help="Toy-data row count.")

    sweep = subcommands.add_parser(
        "sweep",
        help="Run registered methods over a task's repeated splits.",
    )
    sweep.add_argument(
        "--task",
        default="toy",
        help="Task to run (only the built-in 'toy' task is wired so far; "
        "the paper tasks are specified in PLAN.md).",
    )
    sweep.add_argument(
        "--out",
        type=Path,
        default=Path("runs/toy-sweep"),
        help="Run directory to write metrics_long.csv into.",
    )
    sweep.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Registry keys to run (default: every registered method; "
        "methods whose adapters or packages are missing are reported as "
        "skipped, never silently dropped).",
    )
    sweep.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Number of repeated donor/receiver splits.",
    )
    sweep.add_argument(
        "--max-rows",
        type=int,
        default=20_000,
        help="Deterministic row cap applied to the task before splitting.",
    )
    _add_scf_wave_arguments(sweep, "the scf_wealth task")

    harness = subcommands.add_parser(
        "harness",
        help="Run the SCF->CPS population-view experiment.",
    )
    harness.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Run directory (default depends on --profile).",
    )
    harness.add_argument(
        "--profile",
        default="minimal",
        choices=("minimal", "populace-scale"),
        help="minimal: 7 shared predictors, 2 targets, one receiver vintage; "
        "populace-scale: 10 predictors, 4 chained targets, pooled 2023-2025 "
        "receiver.",
    )
    harness.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Registry keys to run (default: every registered method).",
    )
    harness.add_argument(
        "--seeds", type=int, default=10, help="Number of SCF donor/holdout splits."
    )
    harness.add_argument(
        "--max-receiver-rows",
        type=int,
        default=20_000,
        help="Deterministic cap on the CPS receiver sample.",
    )
    harness.add_argument(
        "--constrained-max-cells",
        type=int,
        default=None,
        help="Largest assignment problem, in cells, the constrained hot deck "
        "is asked to solve. By default it is skipped at the population "
        "view's size; 500000000 runs it, at minutes and several gigabytes "
        "per split.",
    )
    _add_scf_wave_arguments(harness, "the SCF donor")

    tables = subcommands.add_parser(
        "tables",
        help="Write the manuscript's LaTeX tables from the run directories.",
    )
    tables.add_argument(
        "--runs-dir", type=Path, default=Path("runs"), help="Runs root."
    )
    tables.add_argument(
        "--out",
        type=Path,
        default=Path("paper/tables"),
        help="Directory the manuscript \\input's tables from.",
    )

    replication = subcommands.add_parser(
        "replication",
        help="Score the SCF 2025 replication against the paper's 2022 runs.",
    )
    replication.add_argument(
        "--runs-dir", type=Path, default=Path("runs"), help="Runs root."
    )
    replication.add_argument(
        "--docs-out",
        type=Path,
        default=Path("docs/scf-2025-replication"),
        help="Directory for the comparison document and its CSVs.",
    )
    replication.add_argument(
        "--tables-out",
        type=Path,
        default=Path("paper/tables"),
        help="Directory for the appendix's generated LaTeX inputs.",
    )

    scf_checks = subcommands.add_parser(
        "scf-checks",
        help="Check SCF weights, the balance-sheet identity, and the Fed's "
        "published tables on both waves.",
    )
    scf_checks.add_argument(
        "--out",
        type=Path,
        default=Path("runs/scf-population-checks"),
        help="Run directory to write manifest.json into.",
    )

    receiver_check = subcommands.add_parser(
        "receiver-check",
        help="Rerun the SCF->CPS experiment's fits with SCF holdout households "
        "as receivers, beside the CPS ones (needs the methods extra).",
    )
    receiver_check.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Run directory (default depends on --profile and --scf-year).",
    )
    receiver_check.add_argument(
        "--profile",
        default="minimal",
        choices=("minimal", "populace-scale"),
        help="The harness profile whose fits are rerun.",
    )
    receiver_check.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Registry keys to run (default: the estimator, the two hot decks "
        "that share its shortfall, and the weighted marginal draw).",
    )
    receiver_check.add_argument(
        "--seeds", type=int, default=10, help="Number of SCF donor/holdout splits."
    )
    receiver_check.add_argument(
        "--scf-year",
        type=int,
        default=2022,
        help="SCF donor wave: 2022 (the paper's) or 2025 (the replication wave).",
    )

    hotdeck_reuse = subcommands.add_parser(
        "hotdeck-reuse",
        help="Measure hot-deck donor reuse in the population view, both waves "
        "(needs the methods extra).",
    )
    hotdeck_reuse.add_argument(
        "--out",
        type=Path,
        default=Path("runs/scf-hotdeck-reuse"),
        help="Run directory to write manifest.json into.",
    )
    hotdeck_reuse.add_argument(
        "--runs-dir", type=Path, default=Path("runs"), help="Runs root."
    )

    gate_check = subcommands.add_parser(
        "gate-check",
        help="Rerun the SCF->CPS experiment's estimator fits and record "
        "whether each sign gate converged (needs the methods extra).",
    )
    gate_check.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Run directory (default depends on --profile and --scf-year).",
    )
    gate_check.add_argument(
        "--profile",
        default="populace-scale",
        choices=("minimal", "populace-scale"),
        help="The harness profile whose fits are rerun.",
    )
    gate_check.add_argument(
        "--task",
        default=None,
        choices=("scf_wealth", "cps_components"),
        help="Check a within-survey task's gates on the sweep's splits "
        "instead of the SCF->CPS experiment's.",
    )
    gate_check.add_argument(
        "--arms",
        nargs="*",
        default=None,
        help="Arms to run (default: every arm the task allows).",
    )
    gate_check.add_argument(
        "--seeds", type=int, default=10, help="Number of SCF donor/holdout splits."
    )
    gate_check.add_argument(
        "--scf-year",
        type=int,
        default=2022,
        help="SCF donor wave: 2022 (the paper's) or 2025 (the replication wave).",
    )

    pinball_weighting = subcommands.add_parser(
        "pinball-weighting",
        help="Within-SCF pinball loss as coded and with weighted imputed "
        "quantiles, both waves (needs the methods extra).",
    )
    pinball_weighting.add_argument(
        "--out",
        type=Path,
        default=Path("runs/scf-pinball-weighting"),
        help="Run directory to write manifest.json into.",
    )
    pinball_weighting.add_argument(
        "--runs-dir", type=Path, default=Path("runs"), help="Runs root."
    )

    conditional = subcommands.add_parser(
        "conditional-fit",
        help="Score conditional fit within a survey: a classifier tries to "
        "tell the receivers' true values from the imputed ones (needs the "
        "methods extra for most methods).",
    )
    conditional.add_argument("--task", default="toy", help="Task to run.")
    conditional.add_argument(
        "--out",
        type=Path,
        default=Path("runs/conditional-fit-toy"),
        help="Run directory to write metrics_long.csv into.",
    )
    conditional.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Registry keys to run (default: every registered method).",
    )
    conditional.add_argument(
        "--seeds", type=int, default=10, help="Number of repeated splits."
    )
    conditional.add_argument(
        "--max-rows",
        type=int,
        default=20_000,
        help="Deterministic row cap applied to the task before splitting.",
    )
    conditional.add_argument(
        "--scf-year",
        type=int,
        default=2022,
        help="SCF wave for the scf_wealth task: 2022 or 2025.",
    )
    conditional.add_argument(
        "--value-reuse",
        action="store_true",
        help="Also record how many receivers share a non-zero imputed value "
        "with another receiver, next to the same share for the true values.",
    )
    conditional.add_argument(
        "--constrained-max-cells",
        type=int,
        default=None,
        help="Size limit, in cells, for the constrained hot deck in this run "
        "(default: the package's).",
    )

    stability = subcommands.add_parser(
        "seed-stability",
        help="Hold SCF donor splits fixed, impute onto the population view's "
        "CPS receivers, and vary only the estimator's seed (needs the methods "
        "extra).",
    )
    stability.add_argument(
        "--scf-year",
        type=int,
        default=2022,
        help="SCF donor wave: 2022 or 2025.",
    )
    stability.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Run directory (default: runs/seed-stability, with the wave as a "
        "suffix when it is not 2022).",
    )
    stability.add_argument(
        "--splits",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Seeds of the donor splits to hold fixed, one at a time.",
    )
    stability.add_argument(
        "--seeds",
        type=int,
        default=20,
        help="Estimator seeds per split and arm.",
    )

    figures = subcommands.add_parser(
        "figures",
        help="Aggregate a run's long-format artifacts into summary tables.",
    )
    figures.add_argument(
        "run_dir",
        type=Path,
        help="A run directory containing metrics_long.csv and/or "
        "harness_long.csv (from `imp sweep` / `imp harness`).",
    )

    words = subcommands.add_parser(
        "words",
        help="Count the manuscript's words as the journal counts them: "
        "without tables, figures and references, with the appendices.",
    )
    words.add_argument(
        "--paper",
        type=Path,
        default=Path("paper"),
        help="The directory that holds index.qmd, macros.tex and sections/.",
    )

    args = parser.parse_args(argv)

    if args.command == "demo":
        from imputation_paper.cli.demo import run_demo

        return run_demo(seed=args.seed, n=args.n)
    if args.command == "sweep":
        from imputation_paper.cli.sweep import run_sweep

        return run_sweep(
            task=args.task,
            out=args.out,
            methods=args.methods,
            n_seeds=args.seeds,
            max_rows=args.max_rows,
            scf_year=args.scf_year,
            scf_dollar_year=args.scf_dollar_year,
        )
    if args.command == "harness":
        from imputation_paper.cli.harness import run_harness

        return run_harness(
            out=args.out,
            methods=args.methods,
            n_seeds=args.seeds,
            max_receiver_rows=args.max_receiver_rows,
            profile=args.profile,
            scf_year=args.scf_year,
            scf_dollar_year=args.scf_dollar_year,
            constrained_max_cells=args.constrained_max_cells,
        )
    if args.command == "tables":
        from imputation_paper.cli.tables import make_tables

        return make_tables(runs_dir=args.runs_dir, out_dir=args.out)
    if args.command == "replication":
        from imputation_paper.cli.replication import make_replication

        return make_replication(
            runs_dir=args.runs_dir,
            docs_out=args.docs_out,
            tables_out=args.tables_out,
        )
    if args.command == "scf-checks":
        from imputation_paper.cli.replication import make_population_checks

        return make_population_checks(out=args.out)
    if args.command == "receiver-check":
        from imputation_paper.cli.receivers import run_receiver_check

        return run_receiver_check(
            out=args.out,
            methods=args.methods,
            n_seeds=args.seeds,
            profile=args.profile,
            scf_year=args.scf_year,
        )
    if args.command == "hotdeck-reuse":
        from imputation_paper.cli.replication import make_hotdeck_reuse

        return make_hotdeck_reuse(out=args.out, runs_dir=args.runs_dir)
    if args.command == "gate-check":
        from imputation_paper.cli.gates import run_gate_check, run_task_gate_check

        if args.task is not None:
            return run_task_gate_check(
                task=args.task,
                out=args.out,
                n_seeds=args.seeds,
                scf_year=args.scf_year,
            )
        return run_gate_check(
            out=args.out,
            arms=args.arms,
            n_seeds=args.seeds,
            profile=args.profile,
            scf_year=args.scf_year,
        )
    if args.command == "pinball-weighting":
        from imputation_paper.cli.replication import make_pinball_weighting

        return make_pinball_weighting(out=args.out, runs_dir=args.runs_dir)
    if args.command == "conditional-fit":
        from imputation_paper.cli.conditional import run_conditional_fit

        return run_conditional_fit(
            task=args.task,
            out=args.out,
            methods=args.methods,
            n_seeds=args.seeds,
            max_rows=args.max_rows,
            scf_year=args.scf_year,
            value_reuse=args.value_reuse,
            constrained_max_cells=args.constrained_max_cells,
        )
    if args.command == "seed-stability":
        from imputation_paper.cli.stability import run_seed_stability

        return run_seed_stability(
            scf_year=args.scf_year,
            out=args.out,
            splits=tuple(args.splits),
            n_seeds=args.seeds,
        )
    if args.command == "figures":
        from imputation_paper.cli.figures import make_figures

        return make_figures(args.run_dir)
    if args.command == "words":
        from imputation_paper.cli.words import run_words

        return run_words(args.paper)
    raise AssertionError(f"Unhandled command {args.command!r}.")  # pragma: no cover
