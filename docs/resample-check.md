# What the estimator's one-off weighted resample costs

This note holds a check that the paper reports as one limitation
(Section 6.4, "One resample per forest"). The paper gives the figures the
limitation needs. The full account is here, with the runs it rests on.

The runs were made after the 2025 replication had been scored, so no rule
was fixed for them in advance. Whether to change the package is a separate
question, in
[PolicyEngine/microcosm#1798](https://github.com/PolicyEngine/microcosm/issues/1798).

## Why

The full estimator applies the weights by resampling its donor rows once for
each forest. Every tree of the forest then draws its own bootstrap sample
from the resampled rows with equal probabilities. A row with a low weight is
often left out of the resample, and a row left out is read by no tree.

On the SCF donor splits the resample is expected to keep 51 percent of the
distinct donor rows, against 63 percent under equal weights. Of the rows
above the weighted 99th percentile of net worth, which the SCF oversamples
and gives low weights, it is expected to keep 7 percent.

## The variant

The check compares the full estimator with one diagnostic variant. The
variant leaves out the one-off resample, and each tree draws its bootstrap
sample from all donor rows with probability proportional to weight. Gates,
chaining and the draw are unchanged, and every gate and forest keeps the
seed it has in the full estimator.

This is how scikit-learn samples from version 1.9 when a forest is fitted
with weights. The paper pins version 1.8, and the variant reproduces that
behaviour under the pinned version
(`src/imputation_paper/experiments/tree_sampling.py`).

The variant is not the estimator the package ships, and it is not one of the
paper's methods. It is kept out of the method registry, so no sweep or table
includes it unless it is named.

## Runs

```bash
export OMP_NUM_THREADS=1
ARMS=(populace_fit populace_fit_per_tree)
uv run imp conditional-fit --task scf_wealth --seeds 30 --methods "${ARMS[@]}" --out runs/conditional-fit-scf-wealth-per-tree
uv run imp conditional-fit --task scf_wealth --scf-year 2025 --seeds 30 --methods "${ARMS[@]}" --out runs/conditional-fit-scf-wealth-2025-per-tree
uv run imp conditional-fit --task cps_components --seeds 30 --methods "${ARMS[@]}" --out runs/conditional-fit-cps-components-per-tree
uv run imp seed-stability --scf-year 2022   # runs/seed-stability
uv run imp seed-stability --scf-year 2025   # runs/seed-stability-2025
uv run imp tables
```

The first three commands rerun the estimator as a control beside the
variant. `imp tables` writes the three tables below
(`paper/tables/resample_*.tex`) only if the control's rows are identical in
the two run directories. The paper does not print these tables.

## Within a survey

The measures are those of the paper's appendix on the direct test of
conditional fit. Classifier AUC is the paired classifier test: a classifier
tries to tell the receivers' true values from the imputed ones given the
predictors, and 0.5 means it cannot. W1 in groups is the Wasserstein-1
distance between imputed and true values within groups of similar receivers,
averaged by group weight. Total is the imputed total as a multiple of the
survey's.

Each table repeats three rows of that appendix's tables and adds the
variant. The constrained hot deck is shown for scale. Cells are means over
30 paired seeds, with the standard deviation across seeds in parentheses.
Bold marks, among the four rows, the AUC closest to 0.5 and the lowest
distance. The totals are not ranked.

SCF, 2022 wave (distances in thousands of 2022 dollars):

| Method | Classifier AUC | Net worth W1 in groups | Net worth total | Debt W1 in groups | Debt total |
|---|---:|---:|---:|---:|---:|
| microcosm-fit | 0.561 (0.026) | **431.46** (141.60) | 0.981 (0.126) | 42.38 (7.87) | 1.03 (0.067) |
| – unweighted | 0.546 (0.027) | 1,328 (852.29) | 2.14 (0.877) | 59.78 (14.29) | 1.22 (0.154) |
| – weights sampled in each tree | 0.546 (0.018) | 477.90 (186.78) | 1.04 (0.170) | **40.94** (7.65) | 1.04 (0.074) |
| Constrained hot deck | **0.526** (0.025) | 1,242 (700.28) | 1.97 (0.706) | 50.47 (12.41) | 1.07 (0.117) |

SCF, 2025 wave (distances in thousands of 2025 dollars):

| Method | Classifier AUC | Net worth W1 in groups | Net worth total | Debt W1 in groups | Debt total |
|---|---:|---:|---:|---:|---:|
| microcosm-fit | 0.564 (0.024) | 404.69 (87.43) | 1.00 (0.124) | 44.27 (7.14) | 1.03 (0.074) |
| – unweighted | 0.542 (0.025) | 825.58 (276.64) | 1.57 (0.265) | 52.31 (10.68) | 1.09 (0.087) |
| – weights sampled in each tree | 0.552 (0.022) | **386.95** (60.15) | 0.984 (0.077) | **42.59** (5.66) | 1.02 (0.065) |
| Constrained hot deck | **0.519** (0.022) | 642.66 (224.10) | 1.32 (0.184) | 46.54 (4.96) | 0.958 (0.061) |

CPS (distances in dollars):

| Method | Classifier AUC | Interest W1 in groups | Interest total | Dividends W1 in groups | Dividends total |
|---|---:|---:|---:|---:|---:|
| microcosm-fit | 0.534 (0.009) | 994.10 (106.90) | 1.02 (0.073) | 430.42 (89.62) | 1.04 (0.165) |
| – unweighted | 0.521 (0.011) | **932.05** (103.36) | 0.979 (0.064) | 418.13 (86.35) | 1.03 (0.175) |
| – weights sampled in each tree | 0.522 (0.010) | 940.73 (114.00) | 1.01 (0.068) | **395.32** (77.23) | 1.00 (0.119) |
| Constrained hot deck | **0.504** (0.009) | 949.89 (129.99) | 0.994 (0.053) | 396.95 (89.26) | 1.06 (0.125) |

### The resample accounts for most of the unweighted ablation's lower AUC

With the weights sampled in each tree, the paired classifier AUC falls from
0.561 to 0.546 on the 2022 wave, from 0.564 to 0.552 on the 2025 wave, and
from 0.534 to 0.522 on the CPS. The fall holds in 21, 23 and 28 of the 30
seeds. It is half of one standard deviation of the null AUC on the two SCF
waves and 1.2 standard deviations on the CPS.

The unweighted ablation scores 0.546, 0.542 and 0.521. The variant is within
0.001 of it on the 2022 wave and on the CPS, and covers about half of the
distance to it on the 2025 wave. The unweighted ablation has no resample and
reads every donor row. So its lower AUC comes mostly from the rows the
resample leaves out, and not from fitting without the weights.

The variant does not change the order of the methods on this test. The
constrained hot deck's AUC stays the lowest (0.526, 0.519 and 0.504). With
two uses allowed per donor the hot deck scores 0.563, 0.562 and 0.550,
against the variant's 0.546, 0.552 and 0.522.

### The dollar measures change little, and not in one direction

On the 2022 wave the variant's net-worth total is 1.04 times the survey's,
against 0.98 for the full estimator, and its within-group distance on net
worth is 11 percent higher. Each difference is about two standard errors of
the paired difference. On the 2025 wave the variant's total is 0.98 against
1.00, and its distance is 4 percent lower. On the CPS its within-group
distances are 5 and 8 percent lower on interest and dividends (2.7 and 1.9
standard errors).

The variant keeps what the weights are there for. Its net-worth total stays
within 4 percent of the survey's on both waves, where the unweighted
ablation's is 2.14 and 1.57 times the survey's.

## With the donors fixed, the upper tail depends on the estimator's seed

In every experiment of the paper, a seed changes the donors, the receivers
and the estimator's draws together. A production file is built once, from
fixed donors onto many receivers, with one seed.

To reproduce that case, `imp seed-stability` holds a donor split of the
SCF-to-CPS experiment's minimal profile fixed, imputes onto the same 20,000
CPS households, and changes only the estimator's seed. It refits the
estimator with twenty seeds for each of three donor splits, in each wave.

As shipped, the imputed 99th percentile of net worth lay more than 25
percent from its split's median in 4 of the 60 fits on the 2022 wave and in
7 of the 60 on the 2025 wave. With the weights sampled in each tree, no fit
of the 120 lay that far from its split's median. The standard deviation of
that percentile across estimator seeds, as a ratio to the donors' and pooled
over the three splits, fell from 0.089 to 0.042 on the 2022 wave and from
0.414 to 0.030 on the 2025 wave.

As shipped, most of that spread comes from the fit and not from the draw.
Drawing twenty times from one fitted estimator per split gave a standard
deviation of 0.039 on the 2022 wave and 0.013 on the 2025 wave. For the
variant, redrawing from one fit gave the same spread as refitting (0.043 and
0.026).

The typical value does not change. Across the six donor splits, the median
99th percentile over estimator seeds was 0.59 to 0.67 of the donors' as
shipped and 0.61 to 0.69 with the variant. The resample therefore adds a
spread to the upper tail of a single imputed file, and it does not move
where that tail sits on average. The shortfall of the imputed 99th
percentile in the SCF-to-CPS experiment is not an effect of the resample.

These figures are in `runs/seed-stability/stability_summary.csv` and
`runs/seed-stability-2025/stability_summary.csv`, with one row per fit in
the `stability_long.csv` beside each.
