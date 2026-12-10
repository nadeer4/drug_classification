import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_val_score, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drugcls import (FEATURES, RuleClassifier, binned_pipeline, load_data, make_models, rule_predict,  # noqa: E402
                     simulate, validate)
from drugcls.cli import main  # noqa: E402
from drugcls.models import engineered_logistic  # noqa: E402

DATA = ROOT / "data" / "drug200.csv"


@pytest.fixture(scope="module")
def data():
    return load_data(DATA)


def test_data_shape_and_classes(data):
    X, y = data
    assert X.shape == (200, 5)
    assert y.value_counts().to_dict() == {"DrugY": 91, "drugX": 54, "drugA": 23, "drugB": 16, "drugC": 16}


def test_recovered_rules_reproduce_every_label(data):
    X, y = data
    assert (rule_predict(X) == y.to_numpy()).all()
    assert RuleClassifier().fit(X, y).score(X, y) == 1.0


def test_thresholds_lie_in_the_observed_gaps(data):
    X, y = data
    assert X.Na_to_K[y != "DrugY"].max() < 14.83 < X.Na_to_K[y == "DrugY"].min()
    high_bp = (X.BP == "HIGH") & (y != "DrugY")
    assert X.Age[high_bp & (y == "drugA")].max() <= 50 < X.Age[high_bp & (y == "drugB")].min()


@pytest.mark.parametrize("bad, message", [
    ({"BP": "VERY HIGH"}, "Unexpected BP"),
    ({"Age": -3}, "Age must be"),
    ({"Na_to_K": np.nan}, "Missing values"),
])
def test_validation_rejects_bad_input(data, bad, message):
    X, y = data
    df = X.head(3).assign(Drug=y.head(3)).copy()
    for k, v in bad.items():
        df.loc[df.index[0], k] = v
    with pytest.raises(ValueError, match=message):
        validate(df)


def test_every_model_fits_and_handles_unseen_category(data):
    X, y = data
    new = X.head(2).copy()
    new["Cholesterol"] = ["VERY HIGH", "NORMAL"]   # unseen level: the one-hot encoder ignores it instead of crashing
    for name, pipe in make_models().items():
        pipe.fit(X, y)
        assert len(pipe.predict(new)) == 2, name


def test_binning_loses_information(data):
    X, y = data
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    tree = make_models()["Decision tree (depth 4)"]
    raw = cross_val_score(tree, X, y, cv=cv).mean()
    binned = cross_val_score(binned_pipeline(tree.named_steps["model"]), X, y, cv=cv).mean()
    assert raw > binned + 0.15


def test_engineered_logistic_is_perfect(data):
    X, y = data
    assert engineered_logistic().fit(X, y).score(X, y) == 1.0


def test_simulator_labels_follow_the_rules_without_noise():
    sim = simulate(2000, seed=1)
    assert (sim.Drug == sim.Drug_true).all()
    assert (rule_predict(sim) == sim.Drug_true).all()
    assert set(sim.Drug) == {"DrugY", "drugA", "drugB", "drugC", "drugX"}


def test_simulator_label_noise_rate():
    sim = simulate(20000, label_noise=0.2, seed=2)
    assert abs((sim.Drug != sim.Drug_true).mean() - 0.2) < 0.01


def test_cli_explains_its_prediction():
    out = main(["--age", "47", "--sex", "M", "--bp", "LOW", "--cholesterol", "HIGH", "--na-to-k", "13.1"])
    assert out.startswith("Predicted drug: drugC")
    assert "Na_to_K" in out
