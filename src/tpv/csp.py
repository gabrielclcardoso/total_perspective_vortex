"""Custom Common Spatial Patterns (CSP) transformer (Ramoser et al., 2000)."""

from typing import Self

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class CSP(BaseEstimator, TransformerMixin):
    """Binary Common Spatial Patterns (CSP) spatial filter + log-variance features."""

    def __init__(self, n_components: int = 8) -> None:
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Fit spatial filters on 3D EEG epochs (n_epochs, n_channels, n_times)."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        if X_arr.ndim != 3:
            raise ValueError(f"Expected 3D X, got {X_arr.ndim}D.")

        classes = np.unique(y_arr)
        if len(classes) != 2:
            raise ValueError(f"Binary CSP requires 2 classes, got {len(classes)}.")

        n_channels = X_arr.shape[1]
        if (
            self.n_components < 2
            or self.n_components % 2 != 0
            or self.n_components > n_channels
        ):
            raise ValueError(
                f"n_components must be an even integer in [2, {n_channels}]."
            )

        # 1. Per-class mean spatial covariance matrices
        cov_a = np.mean([np.cov(e) for e in X_arr[y_arr == classes[0]]], axis=0)
        cov_b = np.mean([np.cov(e) for e in X_arr[y_arr == classes[1]]], axis=0)

        # 2. Composite covariance with tiny ridge for 64-channel stability
        cov_c = cov_a + cov_b
        cov_c += (1e-10 * float(np.trace(cov_c)) / n_channels) * np.eye(n_channels)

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
        projected = self.filters_ @ np.asarray(X, dtype=float)
        var = np.var(projected, axis=2)
        return np.log(np.maximum(var, 1e-12))
