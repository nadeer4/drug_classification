"""Model pipelines. Every preprocessing step lives inside a Pipeline, so it is fitted on training data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, NUMERIC


def _preprocessor(scale: bool = True) -> ColumnTransformer:
    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        # handle_unknown="ignore": a category never seen in training becomes all zeros instead of crashing
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def make_pipeline(model, scale: bool = True) -> Pipeline:
    return Pipeline([("prep", _preprocessor(scale)), ("model", model)])


def make_models(random_state: int = 0) -> dict[str, Pipeline]:
    """Candidate models on the raw (unbinned) features."""
    return {
        "Logistic regression": make_pipeline(LogisticRegression(max_iter=5000, C=10)),
        "Linear SVM": make_pipeline(SVC(kernel="linear", C=10)),
        "RBF SVM": make_pipeline(SVC(kernel="rbf", C=10, gamma="scale")),
        "k-nearest neighbours": make_pipeline(KNeighborsClassifier(n_neighbors=5)),
        "Decision tree (depth 4)": make_pipeline(DecisionTreeClassifier(max_depth=4, random_state=random_state), scale=False),
        "Random forest": make_pipeline(RandomForestClassifier(n_estimators=300, random_state=random_state), scale=False),
        "Gradient boosting": make_pipeline(HistGradientBoostingClassifier(random_state=random_state), scale=False),
    }


# The binning used in my first version of this project: decades of age and 10-unit bands of Na_to_K
AGE_BINS = [0, 19, 29, 39, 49, 59, 69, 80]
NA_TO_K_BINS = [0, 9, 19, 29, 50]


def _bin(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["Age"] = pd.cut(X["Age"], AGE_BINS).astype(str)
    X["Na_to_K"] = pd.cut(X["Na_to_K"], NA_TO_K_BINS).astype(str)
    return X


def binned_pipeline(model) -> Pipeline:
    """Same model, but Age and Na_to_K are first replaced by the original version's bins (all-categorical input)."""
    return Pipeline([
        ("bin", FunctionTransformer(_bin)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ("model", model),
    ])


def interaction_features(X: pd.DataFrame) -> pd.DataFrame:
    """Hand-built features that make the rules linear: Na_to_K above 15, and age above 50 within high blood pressure."""
    X = X.copy()
    X["ratio_high"] = (X["Na_to_K"] > 15).astype(float)
    X["high_bp_older"] = ((X["BP"] == "HIGH") & (X["Age"] > 50)).astype(float)
    X["low_bp_high_chol"] = ((X["BP"] == "LOW") & (X["Cholesterol"] == "HIGH")).astype(float)
    return X


def engineered_logistic() -> Pipeline:
    """Logistic regression with the interaction features above."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), ["Age", "Na_to_K"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("eng", "passthrough", ["ratio_high", "high_bp_older", "low_bp_high_chol"]),
    ])
    return Pipeline([("features", FunctionTransformer(interaction_features)), ("prep", prep),
                     ("model", LogisticRegression(max_iter=5000, C=10))])


def predict_proba_frame(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Class probabilities as a labelled DataFrame."""
    return pd.DataFrame(pipe.predict_proba(X), columns=pipe.classes_, index=X.index)


__all__ = ["make_pipeline", "make_models", "binned_pipeline", "engineered_logistic", "predict_proba_frame",
           "interaction_features", "AGE_BINS", "NA_TO_K_BINS", "np"]
