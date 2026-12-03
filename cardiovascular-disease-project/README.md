# Cardiovascular Disease Prediction

A complete machine-learning project that predicts whether a patient has cardiovascular disease, using the Kaggle [Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) (about 70,000 patient records).

The project covers data cleaning, feature engineering, exploratory analysis, model comparison with cross-validation, evaluation plots, and a saved model.

## Project structure

```
cardiovascular-disease-project/
├── main.py                  # runs the full pipeline from the command line
├── config.py                # paths and modelling settings
├── requirements.txt
├── data/
│   ├── README.md            # how to get the dataset
│   └── cardio_train.csv     # you add this (not included)
├── src/
│   ├── data.py              # loading, cleaning, feature engineering
│   ├── eda.py               # exploratory figures
│   ├── train.py             # model comparison, cross-validation, selection
│   └── evaluate.py          # metrics and evaluation plots
├── notebooks/
│   └── cardio_walkthrough.ipynb   # step-by-step version of main.py
├── tests/
│   ├── conftest.py
│   └── test_data.py         # unit tests for cleaning and features
├── models/                  # saved model (created on run)
└── reports/                 # metrics.json and figures/ (created on run)
```

## Setup

```bash
cd cardiovascular-disease-project
pip install -r requirements.txt
```

Download `cardio_train.csv` from Kaggle and place it in `data/` (see [data/README.md](data/README.md)).

## Run

Run the whole pipeline:

```bash
python main.py
```

Or use a file in another location:

```bash
python main.py --data path/to/cardio_train.csv
```

Or open the walkthrough notebook:

```bash
jupyter notebook notebooks/cardio_walkthrough.ipynb
```

Run the tests:

```bash
pytest
```

## What the pipeline does

1. **Clean.** Removes duplicates and missing values. Removes implausible measurements: blood pressure, height and weight outside medical ranges, and systolic pressure not above diastolic.
2. **Engineer features.** Converts age from days to years, and adds BMI and pulse pressure.
3. **Explore.** Saves figures for target balance, numeric distributions, disease rate by category, and correlations.
4. **Compare models.** Logistic regression, random forest and gradient boosting are scored with 5-fold stratified cross-validated ROC AUC on the training set (80% of the data).
5. **Select and evaluate.** The best model by CV ROC AUC is refit and scored on the held-out 20% test set (accuracy, precision, recall, F1, ROC AUC).
6. **Save.** The model goes to `models/best_model.joblib`, metrics to `reports/metrics.json`, and plots (ROC curves, confusion matrix, permutation feature importance, model comparison) to `reports/figures/`.

## Results

Results are written to `reports/metrics.json` after you run the pipeline on the real data. This section is intentionally left for you to fill in with your own numbers, so they are not presented as results I have verified.

| Model | CV ROC AUC | Test ROC AUC | Test F1 |
|---|---|---|---|
| Logistic regression | | | |
| Random forest | | | |
| Gradient boosting | | | |

## Notes and limitations

- The dataset is self-reported and cross-sectional. The model finds patterns and does not show that any feature causes disease.
- The pipeline uses a 0.5 decision threshold. For screening, a lower threshold that gives higher recall may be preferable, and the choice should be made with clinical input.
- Gender is coded 1/2 in the source data. It is used as provided.
