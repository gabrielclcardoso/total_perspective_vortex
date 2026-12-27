"""scikit-learn Pipeline assembly.

Chains spatial filtering (CSP) with a linear classifier into a unified
scikit-learn Pipeline.
"""

from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from tpv.config import N_COMPONENTS
from tpv.csp import CSP


def create_pipeline(
    csp: TransformerMixin | BaseEstimator | None = None,
    classifier: ClassifierMixin | BaseEstimator | None = None,
    n_components: int = N_COMPONENTS,
) -> Pipeline:
    """Create the scikit-learn BCI Pipeline."""

    if csp is None:
        csp = CSP(n_components=n_components)

    if classifier is None:
        classifier = LinearDiscriminantAnalysis()

    return Pipeline(
        [
            ("csp", csp),
            ("classifier", classifier),
        ]
    )
