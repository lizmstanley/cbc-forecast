from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float64]

MAX_STEPS = 100
TOLERANCE = 1e-9


class Family(StrEnum):
    """`LOGISTIC` for found or not, `GAUSSIAN` for log(number + 1)."""

    LOGISTIC = "logistic"
    GAUSSIAN = "gaussian"


class NotConvergedError(ValueError):
    def __init__(self, steps: int) -> None:
        super().__init__(f"pooled: the fit did not converge in {steps} Newton steps")
        self.steps = steps


@dataclass(frozen=True)
class Design:
    """Rows sorted by group, each group's rows together.

    @param shared: row, then input; its coefficients are the same for every group.
    @param local: row, then input; each group fits its own coefficients for these.
    @param group: each row's group, 0 up to `groups` - 1, in order, each group with a row.
    """

    shared: Array
    local: Array
    group: NDArray[np.intp]
    target: Array

    @property
    def groups(self) -> int:
        return int(self.group[-1]) + 1


@dataclass(frozen=True)
class Penalty:
    """A ridge penalty of strength/2 * (coefficient - prior)^2 on each input; 0 leaves it free.

    @param local_prior: group, then local input.
    """

    shared: Array
    shared_prior: Array
    local: Array
    local_prior: Array


@dataclass(frozen=True)
class Fit:
    """@param local: group, then local input."""

    shared: Array
    local: Array

    def link(self, design: Design) -> Array:
        return np.asarray(
            design.shared @ self.shared + np.sum(design.local * self.local[design.group], axis=1)
        )


def fit(design: Design, penalty: Penalty, family: Family) -> Fit:
    """Penalized maximum likelihood by Newton's method, using that each group's own
    coefficients touch only its rows: the shared coefficients solve a system the size of the
    shared inputs, so the cost grows with the rows, not with the number of groups.

    A Gaussian fit is penalized least squares on half the squared error, so a strength of 10
    is scikit-learn's `Ridge(alpha=10)`, and a logistic strength of 10 is its
    `LogisticRegression(C=0.1)`.

    @throws NotConvergedError: no step size fell below `TOLERANCE` in `MAX_STEPS` steps.
    """
    starts = np.flatnonzero(np.r_[True, design.group[1:] != design.group[:-1]])
    current = Fit(penalty.shared_prior.copy(), penalty.local_prior.copy())
    for _ in range(MAX_STEPS):
        step = _newton_step(design, penalty, family, current, starts)
        current = Fit(current.shared - step.shared, current.local - step.local)
        if max(np.abs(step.shared).max(initial=0), np.abs(step.local).max(initial=0)) < TOLERANCE:
            return current
    raise NotConvergedError(MAX_STEPS)


def fit_one(
    features: Array, target: Array, strength: Array, prior: Array, family: Family
) -> tuple[Array, float]:
    """`fit` for one group whose only local input is a free intercept, solved directly: the
    coefficients, then the intercept.

    @throws NotConvergedError: as `fit`.
    """
    x = np.column_stack([features, np.ones(len(target))])
    penalty = np.r_[strength, 0.0]
    center = np.r_[prior, 0.0]
    coefficients = center.copy()
    for _ in range(MAX_STEPS):
        mean = mean_response(x @ coefficients, family)
        weight = 1.0 if family is Family.GAUSSIAN else mean * (1 - mean)
        hessian = x.T @ (np.reshape(weight, (-1, 1)) * x) + np.diag(penalty)
        gradient = x.T @ (mean - target) + penalty * (coefficients - center)
        step = np.linalg.solve(hessian, gradient)
        coefficients = coefficients - step
        if np.abs(step).max() < TOLERANCE:
            return coefficients[:-1], float(coefficients[-1])
    raise NotConvergedError(MAX_STEPS)


def mean_response(link: Array, family: Family) -> Array:
    if family is Family.GAUSSIAN:
        return link
    return np.asarray(0.5 * (1 + np.tanh(link / 2)))


def _newton_step(
    design: Design, penalty: Penalty, family: Family, current: Fit, starts: NDArray[np.intp]
) -> Fit:
    """The step that, subtracted, solves the quadratic approximation at `current`.

    Eliminates each group's block (its Schur complement) and solves the shared system.
    """
    x, u = design.shared, design.local
    mean = mean_response(current.link(design), family)
    weight = np.ones_like(mean) if family is Family.GAUSSIAN else mean * (1 - mean)
    residual = design.target - mean
    shared_hessian = x.T @ (weight[:, None] * x) + np.diag(penalty.shared)
    shared_gradient = -x.T @ residual + penalty.shared * (current.shared - penalty.shared_prior)
    local_hessian = np.add.reduceat(
        weight[:, None, None] * u[:, :, None] * u[:, None, :], starts, axis=0
    ) + np.diag(penalty.local)
    cross = np.add.reduceat(weight[:, None, None] * u[:, :, None] * x[:, None, :], starts, axis=0)
    local_gradient = -np.add.reduceat(u * residual[:, None], starts, axis=0) + penalty.local * (
        current.local - penalty.local_prior
    )
    inverse = np.linalg.inv(local_hessian)
    reduced = shared_hessian - np.einsum("glk,glm,gmj->kj", cross, inverse, cross)
    rhs = shared_gradient - np.einsum("glk,glm,gm->k", cross, inverse, local_gradient)
    shared_step = np.linalg.solve(reduced, rhs)
    local_step = np.einsum(
        "glm,gm->gl", inverse, local_gradient - np.einsum("glk,k->gl", cross, shared_step)
    )
    return Fit(shared_step, local_step)
