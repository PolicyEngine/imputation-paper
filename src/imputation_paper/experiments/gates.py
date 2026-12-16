"""Whether the estimator's sign gates converge, and a variant in which they do.

The estimator fits one sign gate for each target that has more than one sign
class: a ``HistGradientBoostingClassifier`` at scikit-learn's defaults, given
the donors' survey weights as they come. This module does two things to those
gates for the length of a ``with`` block, without editing the package.

* It records every gate that is fitted and the gate's training loss after its
  first and after its last boosting round. A fit that converges ends below
  where it started. A gate whose loss rose is one that did not converge.
* On request it makes the gates converge: every gate is given its weights
  divided by their mean, and ``l2_regularization=1``. Forests, seeds, chaining
  and the draw are untouched. This is a diagnostic variant and not the
  estimator the paper evaluates.

The loss is the weighted mean negative log-probability of each donor row's own
sign class, under the donors' weights. It does not depend on the scale of the
weights, so the two kinds of gate are compared on one measure.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

__all__ = ["GATE_L2", "GateFit", "recording_gates", "weighted_log_loss"]

#: The ``l2_regularization`` of the gates in the variant that converges.
GATE_L2 = 1.0


@dataclass(frozen=True)
class GateFit:
    """One fitted sign gate.

    Attributes:
        n_columns: Columns the gate was given: the predictors plus the targets
            drawn before this one in the chain.
        first_loss: Training loss after the first boosting round.
        last_loss: Training loss after the last boosting round.
    """

    n_columns: int
    first_loss: float
    last_loss: float

    @property
    def loss_rose(self) -> bool:
        """Whether the fit ended above the loss of its first round."""
        return self.last_loss > self.first_loss


def weighted_log_loss(
    proba: np.ndarray,
    labels: np.ndarray,
    classes: np.ndarray,
    weights: np.ndarray | None,
) -> float:
    """Weighted mean negative log-probability of each row's own class."""
    index = np.searchsorted(classes, labels)
    own = np.clip(proba[np.arange(len(labels)), index], 1e-300, 1.0)
    return float(np.average(-np.log(own), weights=weights))


@contextlib.contextmanager
def recording_gates(
    records: list[GateFit], *, converging: bool = False
) -> Iterator[None]:
    """Record every sign gate fitted inside the block.

    Args:
        records: Receives one :class:`GateFit` per gate, in the order fitted.
        converging: ``False`` leaves the gates as shipped. ``True`` gives each
            gate its weights divided by their mean and builds it with
            ``l2_regularization=GATE_L2``.
    """
    from populace.fit import qrf

    original_fit = qrf.RegimeGatedQRF._fit_gate
    original_make = qrf._make_gate

    def fit_gate(self, features, labels, weights, rng):
        given = weights
        if converging and weights is not None:
            given = np.asarray(weights, dtype=np.float64)
            given = given / given.mean()
        gate = original_fit(self, features, labels, given, rng)
        first = last = float("nan")
        for position, proba in enumerate(gate.staged_predict_proba(features)):
            last = weighted_log_loss(proba, labels, gate.classes_, weights)
            if position == 0:
                first = last
        records.append(
            GateFit(n_columns=features.shape[1], first_loss=first, last_loss=last)
        )
        return gate

    def make_gate(seed):
        return qrf.HistGradientBoostingClassifier(
            random_state=seed, l2_regularization=GATE_L2
        )

    qrf.RegimeGatedQRF._fit_gate = fit_gate
    if converging:
        qrf._make_gate = make_gate
    try:
        yield
    finally:
        qrf.RegimeGatedQRF._fit_gate = original_fit
        qrf._make_gate = original_make
