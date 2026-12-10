"""Loading and validating the drug dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

NUMERIC = ["Age", "Na_to_K"]
CATEGORICAL = ["Sex", "BP", "Cholesterol"]
FEATURES = ["Age", "Sex", "BP", "Cholesterol", "Na_to_K"]
TARGET = "Drug"
LEVELS = {"Sex": {"F", "M"}, "BP": {"HIGH", "LOW", "NORMAL"}, "Cholesterol": {"HIGH", "NORMAL"}}
CLASSES = ["DrugY", "drugA", "drugB", "drugC", "drugX"]


def validate(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Check columns, categorical levels and numeric ranges; raise ValueError with a clear message if anything is off."""
    needed = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[needed].isna().any().any():
        raise ValueError("Missing values found: " + str(df[needed].isna().sum()[lambda s: s > 0].to_dict()))
    for col, levels in LEVELS.items():
        bad = set(df[col].unique()) - levels
        if bad:
            raise ValueError(f"Unexpected {col} values: {sorted(bad)}")
    if not df["Age"].between(0, 120).all() or not (df["Na_to_K"] > 0).all():
        raise ValueError("Age must be 0-120 and Na_to_K must be positive")
    if require_target and set(df[TARGET].unique()) - set(CLASSES):
        raise ValueError(f"Unexpected Drug labels: {sorted(set(df[TARGET].unique()) - set(CLASSES))}")
    return df


def load_data(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read and validate the CSV; return features X and labels y."""
    df = validate(pd.read_csv(path))
    return df[FEATURES], df[TARGET]
