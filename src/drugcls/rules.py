"""The four rules that reproduce every label in the dataset.

They were recovered from a depth-limited decision tree (see the notebook) and match all 200 rows. The exact
thresholds are only known to lie in the gaps between observed values: Na_to_K between 14.642 and 15.015, and
Age between 50 and 51. The midpoints are used here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

NA_TO_K_CUT = (14.642 + 15.015) / 2
AGE_CUT = 50.5


def rule_predict(X: pd.DataFrame) -> np.ndarray:
    """Apply the recovered rules row by row (vectorised)."""
    high_ratio = X["Na_to_K"].to_numpy() > NA_TO_K_CUT
    bp = X["BP"].to_numpy()
    chol = X["Cholesterol"].to_numpy()
    age = X["Age"].to_numpy()
    return np.select(
        [high_ratio, bp == "HIGH", (bp == "LOW") & (chol == "HIGH")],
        ["DrugY", np.where(age <= AGE_CUT, "drugA", "drugB"), "drugC"],
        default="drugX",
    )


class RuleClassifier(ClassifierMixin, BaseEstimator):
    """The rule set wrapped as a scikit-learn classifier, so it can be scored like any fitted model."""

    def fit(self, X, y=None):
        self.classes_ = np.array(["DrugY", "drugA", "drugB", "drugC", "drugX"])
        return self

    def predict(self, X):
        return rule_predict(pd.DataFrame(X))
