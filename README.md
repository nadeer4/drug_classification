# Drug Classification: Rule Recovery and Robustness Under Noise

![tests](https://github.com/nadeer4/drug_classification/actions/workflows/tests.yml/badge.svg)

This project predicts which of five drugs suits a patient from their age, sex, blood pressure, cholesterol and blood sodium-to-potassium ratio (Na_to_K). It uses the 200-patient Kaggle "Drug Classification" dataset.

**About the data:** this dataset is synthetic. Its labels were produced by a small set of rules with no noise, so a model that finds those rules can reproduce every label. Near-perfect accuracy here is therefore expected, and on its own it isn't the interesting result. This project instead asks:

- **What are the rules, and how precisely can 200 patients pin them down?**
- **Which modelling choices hide the rules, and which model families can't represent them?**
- **How do the models behave when the data is noisy, as real clinical data is?** I answer this with a simulator that knows each patient's true drug.

The code is a tested Python package with a command-line tool and continuous integration.

**Full analysis:** [notebooks/drug_classification.ipynb](notebooks/drug_classification.ipynb)

---

## Key results

- **Under noise, how much a model can memorise decides how robust it is.** In simulation, 30% of the training labels were replaced with a wrong drug. A decision tree limited to depth 4 still identified the true drug for **93%** of new patients. The same tree with no depth limit dropped to **68%**, because it memorised the wrong labels. Gradient boosting with default settings fell to 79%.
- **Measurement error sets a ceiling no model can beat.** With 20% error in the Na_to_K reading, even the true rules get only **86%** of patients right. Every model lands 3–5 points below that ceiling, so a more complex model can't help; a more precise measurement would.
- **Binning continuous features hides the decision boundary.** Grouping age into decades and Na_to_K into bands of 10 is a common preprocessing step. I tested every model with and without it, using cross-validation repeated 10 times. Binning cost each model 15–30 points of accuracy, because the real Na_to_K boundary (about 15) falls inside the 10–20 band.
- **Linear models fall short for a structural reason, not a data one.** In cross-validation, logistic regression reaches 96% and tree models 99%. Logistic regression can't represent a sharp cutoff, or an age effect that applies only to high-blood-pressure patients. Even with 800 training patients in simulation it stays below 98%.
- **The rules behind the labels can be recovered, within limits.** A depth-4 decision tree finds four rules that match all 200 patients (table below). The data only narrows the Na_to_K cutoff to somewhere between 14.64 and 15.02, and the age cutoff to between 50 and 51.

| If | Drug |
|---|---|
| Na_to_K above about 15 | DrugY |
| High blood pressure, age 50 or under | drugA |
| High blood pressure, over 50 | drugB |
| Low blood pressure, high cholesterol | drugC |
| Everything else | drugX |

Sex plays no role.

![Label noise](images/label_noise.png)

![Measurement noise](images/measurement_noise.png)

## How the robustness experiments work

`src/drugcls/simulate.py` generates new patients that match the real data's feature distributions, then labels them with the recovered rules. It can then do one of two things:

- **Corrupt a chosen share of labels**, to mimic charting errors or prescribing decisions based on information outside the data.
- **Add multiplicative error to the Na_to_K value the model sees**, to mimic an imprecise lab measurement.

The simulator keeps each patient's true drug, so every model is trained on noisy data but scored against the truth. This shows which models learn the underlying pattern and which ones learn the noise. Each result is averaged over 10 training sets of 200 patients, scored on 5,000 new patients.

## Effect of binning

![Binning ablation](images/binning_ablation.png)

![Threshold gap](images/threshold_gap.png)

All preprocessing (one-hot encoding, scaling, binning) sits inside a scikit-learn `Pipeline`, so it is fitted on the training folds only. Evaluation uses repeated stratified 5-fold cross-validation (10 repeats, 50 fits per model), so no single train/test split drives the comparison.

## Why models differ

![Decision boundary](images/decision_boundary.png)

- **The depth-4 tree jumps from 0 to 1** right inside the gap where the true boundary lies.
- **The random forest blurs that step slightly,** because it averages many trees.
- **Logistic regression spreads the change over several units** and puts its midpoint near 16. That's why it misclassifies patients between 15 and 16.

![Learning curve](images/learning_curve.png)

**Closing the gap for linear models.** Logistic regression is perfect when given three hand-built features that encode the cutoffs: Na_to_K above 15, high blood pressure and age over 50, and low blood pressure with high cholesterol. This shows the model's limit was its inputs. The cross-validated score for this version is optimistic, though: I chose the cutoffs after looking at all 200 patients, so it isn't an estimate of performance on new data.

## Command-line tool

```bash
cd src
python -m drugcls.cli --age 60 --sex F --bp HIGH --cholesterol NORMAL --na-to-k 10
```

```
Predicted drug: drugB
Because:
  - Na_to_K = 10 <= 14.83
  - BP is HIGH
  - Age = 60 > 50.50
```

The tool checks the input before predicting: unknown categories, impossible ages and missing values raise a clear error. The explanation is the exact path the patient took through the fitted tree.

## Project structure

```
├── src/drugcls/
│   ├── data.py          # loading and input validation
│   ├── models.py        # scikit-learn pipelines, binned variant (for comparison), engineered features
│   ├── rules.py         # the recovered rule set, also usable as a scikit-learn classifier
│   ├── simulate.py      # patient simulator with label noise and measurement error
│   └── cli.py           # command-line prediction with an explanation
├── tests/test_drugcls.py  # 12 tests: rules reproduce every label, validation, unseen categories,
│                          # binning comparison, simulator noise rate, CLI output
├── notebooks/drug_classification.ipynb   # full analysis with outputs
├── data/drug200.csv
├── images/
├── pyproject.toml
├── requirements.txt
└── .github/workflows/tests.yml   # runs the tests on every push (Python 3.11 and 3.12)
```

## Run it

```bash
pip install -r requirements.txt
pytest                        # 12 tests
jupyter notebook notebooks/drug_classification.ipynb
```

The notebook takes about 12 minutes to run, mostly for the simulation experiments (several hundred model fits). All random seeds are fixed.

## Limitations

- **The data is synthetic.** Its labels follow simple rules, not real prescribing practice. The rules describe this dataset, not medical guidance.
- **The simulator is built on the recovered rules and assumes the features are independent.** The real data supports that assumption (for example, the correlation between age and Na_to_K is −0.06). The robustness results show how different models respond to noise, not how they would perform on real clinical data.
