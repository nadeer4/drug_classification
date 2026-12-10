"""Command-line prediction.

    python -m drugcls.cli --age 47 --sex M --bp LOW --cholesterol HIGH --na-to-k 13.1

Trains the chosen model on data/drug200.csv (a fraction of a second) and prints the predicted drug, the class
probabilities and, for the decision tree, the exact rule path that led to the prediction.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .data import FEATURES, load_data, validate
from .models import make_pipeline

DATA = Path(__file__).resolve().parents[2] / "data" / "drug200.csv"


def explain_tree(pipe, row: pd.DataFrame) -> list[str]:
    """The sequence of tests the fitted tree applies to one patient."""
    prep, tree = pipe.named_steps["prep"], pipe.named_steps["model"]
    x = prep.transform(row)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    t = tree.tree_
    node, steps = 0, []
    while t.children_left[node] != t.children_right[node]:
        f, thr = t.feature[node], t.threshold[node]
        value = x[0, f]
        if names[f].startswith(("BP_", "Sex_", "Cholesterol_")):
            col, level = names[f].split("_", 1)
            steps.append(f"{col} {'is' if value > thr else 'is not'} {level}")
        else:
            steps.append(f"{names[f]} = {value:g} {'>' if value > thr else '<='} {thr:.2f}")
        node = t.children_right[node] if value > thr else t.children_left[node]
    return steps


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description="Predict the drug class for one patient.")
    ap.add_argument("--age", type=float, required=True)
    ap.add_argument("--sex", choices=["F", "M"], required=True)
    ap.add_argument("--bp", choices=["HIGH", "LOW", "NORMAL"], required=True)
    ap.add_argument("--cholesterol", choices=["HIGH", "NORMAL"], required=True)
    ap.add_argument("--na-to-k", type=float, required=True, help="sodium-to-potassium ratio in blood")
    args = ap.parse_args(argv)

    row = validate(pd.DataFrame([{"Age": args.age, "Sex": args.sex, "BP": args.bp, "Cholesterol": args.cholesterol,
                                  "Na_to_K": args.na_to_k}]), require_target=False)[FEATURES]
    X, y = load_data(DATA)
    pipe = make_pipeline(DecisionTreeClassifier(max_depth=4, random_state=0), scale=False).fit(X, y)
    drug = pipe.predict(row)[0]
    lines = [f"Predicted drug: {drug}", "Because:"] + [f"  - {s}" for s in explain_tree(pipe, row)]
    out = "\n".join(lines)
    print(out)
    return out


if __name__ == "__main__":
    main()
