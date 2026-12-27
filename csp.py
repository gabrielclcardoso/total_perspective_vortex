"""Custom Common Spatial Patterns (CSP) transformer and sklearn Pipeline factory."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from preprocessing import N_COMPONENTS


class CSP(BaseEstimator, TransformerMixin):
    """Binary Common Spatial Patterns spatial filter + log-variance features."""

    def __init__(self, n_components: int = N_COMPONENTS) -> None:
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: np.ndarray) -> CSP:
        """Fit spatial filters on 3D EEG epochs (n_epochs, n_channels, n_times)."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        if X_arr.ndim != 3:
            raise ValueError(f"Expected 3D X, got {X_arr.ndim}D.")
        if y_arr.ndim != 1 or len(y_arr) != X_arr.shape[0]:
            raise ValueError("y must be 1D with the same length as X.")
        if X_arr.shape[2] < 2:
            raise ValueError("Each epoch must contain at least 2 time samples.")
        if not np.isfinite(X_arr).all():
            raise ValueError("X must contain only finite values.")

        classes = np.unique(y_arr)
        if len(classes) != 2:
            raise ValueError(f"Binary CSP requires 2 classes, got {len(classes)}.")

        n_channels = X_arr.shape[1]
        if (
            isinstance(self.n_components, bool)
            or not isinstance(self.n_components, int)
            or self.n_components < 2
            or self.n_components % 2 != 0
            or self.n_components > n_channels
        ):
            raise ValueError(
                f"n_components must be an even integer in [2, {n_channels}]."
            )

        # 1. Per-class mean spatial covariance matrices
        cov_a = np.mean([np.cov(e) for e in X_arr[y_arr == classes[0]]], axis=0)
        cov_b = np.mean([np.cov(e) for e in X_arr[y_arr == classes[1]]], axis=0)

        # 2. Composite covariance with scale-invariant ridge (fallback for zero-variance X)
        cov_c = cov_a + cov_b
        scale = float(np.trace(cov_c)) / n_channels
        ridge = 1e-10 * scale if scale > 0.0 else 1.0
        cov_c += ridge * np.eye(n_channels)

        # 3. Generalized eigendecomposition (ascending eigenvalues: Class B -> Class A)
        _, eigenvectors = eigh(cov_a, cov_c)

        # 4. Keep n_components // 2 filters from each extreme as rows: (k, n_channels)
        half = self.n_components // 2
        self.filters_: np.ndarray = np.hstack(
            [eigenvectors[:, :half], eigenvectors[:, -half:]]
        ).T
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project epochs through CSP filters and return log-variance features."""
        check_is_fitted(self, "filters_")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 3:
            raise ValueError(f"Expected 3D X, got {X_arr.ndim}D.")
        if X_arr.shape[1] != self.filters_.shape[1]:
            raise ValueError(
                f"Expected {self.filters_.shape[1]} channels, got {X_arr.shape[1]}."
            )
        projected = self.filters_ @ X_arr
        var = np.var(projected, axis=2)
        return np.log(np.maximum(var, 1e-12))


def make_pipeline(n_components: int = N_COMPONENTS) -> Pipeline:
    """Build the scikit-learn CSP + LinearDiscriminantAnalysis pipeline."""
    return Pipeline(
        [
            ("csp", CSP(n_components=n_components)),
            ("classifier", LinearDiscriminantAnalysis()),
        ]
    )
