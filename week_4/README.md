# Week 4: HR metrics and predictive analytics

This demonstration predicts the fictional `Attrition` flag using the **synthetic** raw Week 1 snapshot. It is not a model for scoring real employees or making employment decisions.

From the repository root (Python 3.11 or newer):

```sh
python -m pip install -r week_4/requirements.txt
python week_4/train_attrition.py
```

The default input is `data/raw_hr_data.csv`, resolved relative to the script. Use `--data PATH` or `--out DIRECTORY` for an explicit input or separate results folder. The script recreates `metrics.json`, `coefficients.csv`, and `evaluation_charts.png`. The Word report describes the business question, split, leakage checks, tests, and limits. The model is reproducible from the script; no serialized estimator is needed.

## Workflow and results

- Deduplicate identical rows and require one record per ID. Apply fixed domain and formatting rules without learning statistics. Exclude employee ID, hire date and the target from features.
- Split 800 training and 200 test records with seed 42, stratified by attrition. Fit all learned preprocessing inside the pipeline, including within training folds. Use five training folds to estimate ranking variability and select an illustrative operating threshold without using test labels.
- On the test set, logistic ROC AUC is **0.696** and average precision is **0.252** versus **0.500** and **0.135** for a class-prior baseline. A threshold of 0.50 misses all 27 exits despite 86.5% accuracy. At the training-selected threshold (about 0.104), the model detects 21 exits, misses six, and flags 79 records for fictional employees who stayed.
- Holdout rankings and thresholds demonstrate a known synthetic process, not a deployable HR system. This is not longitudinal data and does not establish causation, future retention, or probability calibration.

The L2-regularized coefficients use standardized numeric features and complete one-hot feature sets. Treat individual coefficients as model diagnostics, not independent odds ratios or causal effects.
