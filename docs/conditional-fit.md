# A direct test of conditional fit within each survey

This note holds the longer account of a test that the paper reports in its
second appendix, "A direct test of conditional fit within each survey". The
appendix defines the measures and gives the three survey tables and the main
results. This note adds the details the appendix leaves out and the results
on the OpenML datasets, which the paper does not print.

The within-survey tables of the paper's Section 5 compare one imputed
variable at a time with the donor's distribution. The test here scores
conditional fit directly. It was added after the 2025 replication had been
scored, so no rule was fixed for it in advance, and the two waves are
reported on the same footing. Section 6.2 of the paper gives its main
result. Section numbers below are the paper's.

## Where the numbers are

`imp conditional-fit` refits every method on the sweep's splits with the
sweep's seeds, so it scores the same draws, and it writes one run directory
for each task under `runs/conditional-fit-*`. The README lists the commands
("Conditional fit within each survey"). `imp tables` builds the appendix's
three tables from the survey runs (`paper/tables/conditional_fit_*.tex`),
and the survey figures in this note come from the same runs.

The OpenML runs feed no table of the paper. The table of OpenML results
below gives each method's mean over the ten seeds of
`runs/conditional-fit-openml-*/metrics_long.csv`, and a test checks it
against those files.

## Measures

### Paired classifier test

The within-survey metrics of Section 3.4 look at one imputed variable at a
time. They cannot tell a method that follows the predictors from one that
draws each variable from the right distribution and ignores them. Within a
survey the receivers' true values are known, so conditional fit can be
tested directly.

We make two copies of the receiver rows. One copy carries each row's true
target values and the other carries the imputed ones. The predictors and the
weights are the same in both. A gradient-boosted classifier is trained to
tell the two copies apart from the predictors and the targets together, and
we report its cross-validated AUC under the receiver weights. Both copies of
a row sit in the same fold, so the classifier is never tested on a row whose
other copy it was trained on. Because the predictors are identical in the
two copies, the classifier can separate them only through how the targets
vary with the predictors and with each other. An AUC of 0.5 means it cannot
separate them, and a lower AUC is better.

This test differs from the classifier two-sample test of Section 3.3, which
compares two different sets of households. To show how far its AUC moves by
chance, we repeat it with the labels of a random half of the rows swapped.
If the imputed values followed the true conditional distribution, either
copy of a row could carry either label, so the repeat is a draw from the
test's distribution when the imputation is right. We call its result the
null AUC.

### Wasserstein-1 distance within groups

The classifier counts households. Every receiver has the same say in it,
whatever its wealth, so a method can score well while misplacing a few very
large values, and those are what move a total. We therefore pair the
classifier with a conditional measure in dollars. The receivers are divided
into groups of similar households. Within each group we compute the weighted
W1 distance between the imputed values and the same rows' true values. We
report the average of the group distances, weighted by each group's total
weight.

In the SCF task the groups are the fifths of household income crossed with
three age bands (under 40, 40 to 64, and 65 or over), 15 in all. In the CPS
task they are the adults with no earnings and the thirds of those with
earnings, crossed with the same age bands, 12 in all. The cut points are
weighted quantiles of the task's full sample, so every split and every
method is scored on the same groups. A group with fewer than five receivers
in a split is left out of that split's average.

### Imputed total

Beside the within-group distance we report each target's imputed total as a
multiple of the survey's. It is the weighted mean of the imputed values over
the receivers, divided by the weighted mean of the true values in the task's
full sample. A value of 1 reproduces the survey's total.

### Seeds

The three measures refit every method on the same splits with the same seeds
as the within-survey tables, so they score the same draws. On the three
survey tasks they use 30 seeds, the ten of the other tables and twenty more.
On the OpenML datasets they use the ten.

## Results

The appendix prints three tables: the 2022 wave of the SCF, the 2025 wave,
and the CPS.

### The classifier puts the constrained hot deck first

On the SCF the constrained hot deck's AUC is the closest to 0.5 of any
method, at 0.526 on the 2022 wave and 0.519 on the 2025 wave. The full
estimator's is 0.561 and 0.564, and the hot deck's is the lower of the two
in 27 and 29 of the 30 seeds. For scale, the full estimator's null AUC has a
standard deviation of 0.029 and 0.025 across seeds, so the two methods are
1.2 and 1.8 of those standard deviations apart.

The nearest-neighbour hot deck is close to the full estimator (0.573 and
0.569; the estimator's AUC is the lower in 17 and 16 of the 30 seeds). The
two hot decks that draw among the nearest donors are behind it. The random
hot deck scores 0.609 and 0.613. The weighted random hot deck scores 0.611
and 0.612, higher than the full estimator in every seed of both waves.

The methods the classifier separates most easily from the truth are the two
linear ones and the draw that ignores the predictors. OLS scores 0.977 and
0.970, linear quantile regression 0.888 and 0.860, and the weighted marginal
draw 0.790 and 0.789. The microimpute forest scores 0.689 and 0.683.

### The constrained hot deck's lead comes from its limit on donor use

The constrained hot deck lets a donor serve at most as many receivers as
there are receivers for each donor, rounded up (Section 3.2). The test holds
out one row for every four donors, so the limit is one, and no donor's
record is given to two receivers. The receivers' true values are like that
too. On the SCF, 3.7 and 2.8 percent of the receivers with non-zero net
worth have the same value as another receiver. Under the constrained hot
deck the share is 3.5 and 3.2 percent. Under the nearest-neighbour hot deck
it is 31 and 30 percent, and under the full estimator 39 and 38 percent. A
classifier can learn that receivers with similar predictors were given the
same value.

To test whether the limit is what the classifier rewards, we reran the
constrained hot deck with two uses allowed per donor and nothing else
changed. It is the row beneath the constrained hot deck in the appendix's
three tables. Its AUC rises from 0.526 to 0.563 on the 2022
wave, from 0.519 to 0.562 on the 2025 wave, and from 0.504 to 0.550 on the
CPS, in every one of the 30 seeds. With two uses the hot deck is level with
the full estimator on the SCF (0.561 and 0.564) and behind it on the CPS
(0.534), and 30 and 29 percent of its receivers share a value.

The lead is therefore not evidence that a matched record is a closer
conditional draw than the forest's. It shows that the hot deck hands out its
donors without repeating one, and this test's split is what allows that. A
limit of one use can hold only where donors outnumber receivers. A file
imputed onto many more receivers than there are donors must repeat donor
records under any method that draws from them. On the CPS the true amounts
repeat as well (71 percent of receivers with interest income share its
amount with another receiver), so the share of repeated values is not
informative there, and the two-use result is the evidence.

### In dollars the order reverses on the SCF

The constrained hot deck does not use the weights when it chooses a donor,
and the SCF oversamples wealthy households. Its imputed net worth adds up to
1.97 times the survey's total on the 2022 wave and 1.32 times on the 2025
wave. The full estimator's adds up to 0.98 and 1.00 times. The
nearest-neighbour and random hot decks, which also choose donors without the
weights, overstate the total by similar amounts (1.80 and 2.05 times on the
2022 wave, 1.35 and 1.41 on the 2025 wave). So does the unweighted ablation
(2.14 and 1.57). The classifier does not show this, because the households
that are given too much wealth are few.

The within-group distance does show it. On net worth the full estimator's
distance is the lowest of any method on both waves, 431 and 405 thousand
dollars. The weighted random hot deck's is 1.4 times the estimator's on both
waves, the constrained hot deck's is 2.9 and 1.6 times, and the
nearest-neighbour hot deck's is 2.6 and 1.8 times. Against each of the
three, the estimator's distance is the lower in 28 or 29 of the 30 seeds.

On debt, which has no comparable tail, the methods are closer. The full
estimator's distance is the lowest on the 2022 wave and 1 percent above the
lowest, the microimpute forest's, on the 2025 wave. The nearest-neighbour,
weighted random and constrained hot decks are 4 to 19 percent above the
estimator, and every method's debt total is between 0.94 and 1.22 times the
survey's.

The two measures therefore disagree about the constrained hot deck on the
SCF. It is the method the classifier finds hardest to tell from the truth,
and it doubles the wealth total on the 2022 wave. The measures agree about
the weighted random hot deck, which is behind the full estimator on both.
The unweighted ablation shows the same disagreement as the constrained hot
deck. Its AUC (0.546 and 0.542) is lower than the full estimator's in 21 and
24 of the 30 seeds, and its net-worth total is 2.14 and 1.57 times the
survey's.

### On the CPS the constrained hot deck is at least level on every measure

The CPS person weights carry little information about the two targets, and
neither target has a tail like net worth's. The constrained hot deck's AUC
is 0.504, against 0.534 for the full estimator, and it is the lower of the
two in 29 of the 30 seeds. The full estimator's null AUC has a standard
deviation of 0.010 across seeds, so the two are about three of those
standard deviations apart. In dollars the two are level. The hot deck's
within-group distances are 4 and 8 percent below the estimator's on interest
and dividends, each less than two standard errors of the paired difference,
and its totals are 0.99 and 1.06 times the survey's against the estimator's
1.02 and 1.04.

The weighted random hot deck is also ahead of the full estimator on the
classifier here (0.525, lower in 23 of the 30 seeds) and level with it in
dollars. The nearest-neighbour hot deck is behind on both. Its AUC is 0.694
and its totals are 0.82 and 0.80 times the survey's. It takes the first of
several donors at the same distance, and most receivers on this task have
such ties (Section 6.4). We did not vary that rule. The unweighted ablation
is at least level with the full estimator on every measure in the table. Its
AUC is 0.521, lower in 27 of the 30 seeds, and its within-group distance on
interest is 6 percent lower.

### Switching off chaining or the gates raises the estimator's AUC

Fitting the targets independently raises the AUC from 0.561 to 0.587 on the
2022 wave, from 0.564 to 0.585 on the 2025 wave, and from 0.534 to 0.579 on
the CPS. Switching the gates off raises it to 0.578, 0.590 and 0.566. On the
CPS each rise holds in all 30 seeds. On the SCF the rise from switching
chaining off holds in 24 and 26 seeds and the rise from switching the gates
off in 21 and 20.

The marginal metrics of Section 5.3 showed no effect of chaining on the CPS
while the gates were on, because they score one variable at a time. The
classifier scores the targets together and does show one. The dollar
measures move little with either switch. With chaining or the gates off,
every within-group distance is within 13 percent of the full estimator's,
and the totals stay between 0.94 and 1.06 times the survey's. The exception
is the dividend total with the gates off, which falls to 0.72 of the
survey's (0.78 with chaining off as well).

### On the OpenML datasets the hot decks' scores depend on the units of the predictors

These six datasets have uniform weights and one target, and each was run on
ten seeds. With uniform weights the matching package does not standardize
the predictors, so the hot decks match on their original units there
(Section 6.4). The constrained hot deck's AUC is lower than the full
estimator's in all ten seeds on three datasets: `abalone` (0.506 against
0.560), `brazilian_houses` (0.507 against 0.526), and `onlinenewspopularity`
(0.522 against 0.547). The two are level on `space_ga` (0.543 and 0.557).
The estimator's AUC is lower than every hot deck's on `elevators` (0.547,
against 0.619 for the constrained hot deck) and `house_sales` (0.535 against
0.718). We did not rerun the hot decks on standardized predictors, so we do
not read those two datasets as evidence for the estimator. On the other
three the weights are uniform, so the constrained hot deck's lead cannot
come from the weights. Its limit there is one use per donor, as on the
survey tasks.

The table gives the mean AUC of the paired classifier test over ten seeds.
An AUC of 0.5 means the classifier cannot tell the imputed values from the
true ones. The unchained arms and the random hot deck are left out, because
with one target and uniform weights they coincide with rows shown.

| Method | `space_ga` | `elevators` | `brazilian_houses` | `onlinenewspopularity` | `abalone` | `house_sales` |
| --- | --- | --- | --- | --- | --- | --- |
| microcosm-fit | 0.557 | 0.547 | 0.526 | 0.547 | 0.560 | 0.535 |
| – unweighted | 0.530 | 0.540 | 0.508 | 0.546 | 0.549 | 0.525 |
| – ungated | 0.559 | 0.547 | 0.526 | 0.547 | 0.560 | 0.535 |
| QRF (microimpute) | 0.573 | 0.558 | 0.524 | 0.611 | 0.539 | 0.534 |
| OLS | 0.592 | 0.978 | 0.504 | 0.919 | 0.984 | 0.792 |
| Quantile regression | 0.876 | 0.976 | 0.504 | 0.833 | 0.981 | 0.705 |
| NND hot deck | 0.564 | 0.622 | 0.517 | 0.536 | 0.524 | 0.726 |
| Weighted random hot deck | 0.591 | 0.669 | 0.540 | 0.555 | 0.519 | 0.749 |
| Constrained hot deck | 0.543 | 0.619 | 0.507 | 0.522 | 0.506 | 0.718 |
| Weighted marginal draw | 0.730 | 0.726 | 0.945 | 0.589 | 0.727 | 0.833 |

### What the test shows, and its limits

The metrics of Section 5 left open whether the methods were as close as they
looked. The direct test shows that they differ. It does not say which method
is better, because that depends on the use. The classifier gives every
household the same say. The dollar measures are moved by the few households
that hold most of the wealth. A file used to cost a policy that bears on
wealth depends on totals and on the top of the distribution, which the
dollar measures score. The classifier's order also depends on the test's
split. Where donors outnumber receivers, a method that never repeats a donor
scores best on it. A production file has many more receivers than donors,
and no method that draws from donor records can avoid repeating them there
(Section 5.5).

Two limits apply. The survey tasks have three to ten predictors and at most
four targets, and no task here tests whether the comparison changes when
there are more predictors and close donors become scarce. And the test was
run with four donors for each receiver, which is what lets a limit of one
use per donor hold. We ran one other limit and no other split (Section 6.5).
