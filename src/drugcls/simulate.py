"""A simulator that generates new patients like the real ones, labels them with the recovered rules, and can add noise.

Real prescribing data is never this clean. The simulator lets me test how each model copes with realistic problems
the dataset doesn't have: mislabelled cases and imprecise lab measurements. Because the true rule is known, every
model can be scored against the *true* drug, not the noisy label it was trained on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rules import rule_predict

# Marginal distributions estimated from data/drug200.csv
P_SEX = {"F": 0.48, "M": 0.52}
P_BP = {"HIGH": 0.385, "LOW": 0.32, "NORMAL": 0.295}
P_CHOL = {"HIGH": 0.515, "NORMAL": 0.485}
AGE_RANGE = (15, 74)
LOG_NA_TO_K = (2.69, 0.42)   # mean and SD of log(Na_to_K)
CLASSES = np.array(["DrugY", "drugA", "drugB", "drugC", "drugX"])


def simulate(n: int, label_noise: float = 0.0, measurement_noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Generate n patients.

    label_noise: share of rows whose observed Drug is replaced by a random different drug.
    measurement_noise: coefficient of variation of multiplicative error on the *observed* Na_to_K
        (the true value decides the drug; the model only sees the noisy measurement).
    Returns the observed features, the observed label `Drug`, and the true label `Drug_true`.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Age": rng.integers(AGE_RANGE[0], AGE_RANGE[1] + 1, n),
        "Sex": rng.choice(list(P_SEX), n, p=list(P_SEX.values())),
        "BP": rng.choice(list(P_BP), n, p=list(P_BP.values())),
        "Cholesterol": rng.choice(list(P_CHOL), n, p=list(P_CHOL.values())),
        "Na_to_K": np.round(np.exp(rng.normal(*LOG_NA_TO_K, n)), 3),
    })
    df["Drug_true"] = rule_predict(df)
    if measurement_noise > 0:
        df["Na_to_K"] = np.round(df["Na_to_K"] * np.exp(rng.normal(0, measurement_noise, n)), 3)
    df["Drug"] = df["Drug_true"]
    flip = rng.random(n) < label_noise
    for i in np.flatnonzero(flip):
        df.loc[i, "Drug"] = rng.choice(CLASSES[CLASSES != df.loc[i, "Drug_true"]])
    return df
