"""Case-wise loss normalization and empirical performance profile counts.

Score matrices have shape ``(n_cases, n_methods)`` with larger scores preferred.
Callers define configurations and aggregate training seeds before using these
helpers. No configurations, widths, or seeds are pooled here.
"""

from typing import Optional, Tuple

import numpy as np


def _finite_array(values: np.ndarray, *, name: str, ndim: int) -> np.ndarray:
    """Validate a nonempty finite numeric array with the requested dimension."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    if array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D array; got shape {array.shape}.")
    if array.size == 0:
        raise ValueError(f"{name} must be nonempty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def relative_loss(scores: np.ndarray, *, atol: float = 1e-12) -> np.ndarray:
    """Normalize return loss using each configuration's best and worst methods.

    Args:
        scores: Finite, nonempty 2D case-by-method score matrix. Larger is better.
        atol: Finite, nonnegative absolute tolerance for an all-method tie.

    Returns:
        ``(row_max - scores) / (row_max - row_min)`` with the input shape.
        Rows whose spread is at most ``atol`` receive zeros for every method,
        treating all methods as tied best. With two methods, other rows have
        losses exactly zero and one. No statistical tie criterion is applied.

    Raises:
        ValueError: Scores are empty, nonfinite, or not a numeric 2D matrix,
            or ``atol`` is nonfinite or negative.
    """
    scores = _finite_array(scores, name="scores", ndim=2)
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative.")
    best = np.max(scores, axis=1, keepdims=True)
    spread = best - np.min(scores, axis=1, keepdims=True)
    return np.divide(
        best - scores,
        spread,
        out=np.zeros_like(scores),
        where=spread > atol,
    )


def expert_shortfall(scores: np.ndarray) -> np.ndarray:
    """Return unclipped shortfalls from expert/random-normalized returns.

    Args:
        scores: Finite, nonempty 2D case-by-method normalized return matrix,
            where expert return is one and random-policy return is zero.

    Returns:
        ``1 - scores`` with the input shape, including negative shortfalls
        above expert return and shortfalls greater than one below random return.

    Raises:
        ValueError: Scores are empty, nonfinite, or not a numeric 2D matrix.
    """
    scores = _finite_array(scores, name="scores", ndim=2)
    return 1.0 - scores


def empirical_cdf(
    values: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
    *,
    fraction: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Count observations less than or equal to each profile threshold.

    Args:
        values: Finite, nonempty 1D vector, such as one method's case losses.
        thresholds: Finite, nonempty, nondecreasing 1D thresholds. If omitted,
            use the sorted unique observed values. Repeated thresholds are valid.
        fraction: Divide cumulative counts by the number of observations.

    Returns:
        A pair ``(x, y)`` of thresholds and inclusive cumulative counts, or
        cumulative fractions when ``fraction=True``. Float thresholds retain
        their values without rounding or binning.

    Raises:
        ValueError: Values or thresholds are empty, nonfinite, or not numeric
            1D arrays, or supplied thresholds decrease.
    """
    values = _finite_array(values, name="values", ndim=1)
    if thresholds is None:
        x = np.unique(values)
    else:
        x = _finite_array(thresholds, name="thresholds", ndim=1)
        if np.any(x[1:] < x[:-1]):
            raise ValueError("thresholds must be nondecreasing.")
    y = np.searchsorted(np.sort(values), x, side="right")
    if fraction:
        y = y / values.size
    return x, y
