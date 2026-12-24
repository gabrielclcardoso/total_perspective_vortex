"""scikit-learn Pipeline assembly.

Chains spatial filtering (CSP) with a linear classifier into a unified
scikit-learn Pipeline.
"""

import mne
from mne.decoding import CSP
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from tpv.config import N_COMPONENTS

mne.set_log_level("ERROR")


def create_pipeline(
    csp: TransformerMixin | BaseEstimator | None = None,
    classifier: ClassifierMixin | BaseEstimator | None = None,
    n_components: int = N_COMPONENTS,
) -> Pipeline:
    """Create the scikit-learn BCI Pipeline."""

    if csp is None:
        csp = CSP(n_components=n_components, log=True, norm_trace=False)

    if classifier is None:
        classifier = LinearDiscriminantAnalysis()

    return Pipeline(
        [
            ("csp", csp),
            ("classifier", classifier),
        ]
    )
