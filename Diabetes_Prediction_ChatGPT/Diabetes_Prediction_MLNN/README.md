# Diabetes Prediction Using Random Forest and XGBoost

## Project Overview

This project investigates diabetes prediction using Random Forest and XGBoost binary classification algorithms. The implementation includes systematic data cleaning, exploratory data analysis, leakage-safe preprocessing, stratified cross-validation, hyperparameter optimisation, held-out testing and model interpretability.

## Dataset

Dataset: MLNN_assignment_data_2026A.xlsx

| Dataset characteristic | Value |
|---|---:|
| Original records | 776 |
| Cleaned records | 768 |
| Removed duplicate records | 8 |
| Data retention | 98.97% |
| Predictor variables | 8 |
| Negative outcomes | 500 |
| Positive outcomes | 268 |
| Target classes | 2 |

## Predictor Variables

- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

The target variable is Outcome, where 0 represents a negative diabetes outcome and 1 represents a positive diabetes outcome.

## Implementation Methodology

1. Environment configuration and dataset loading.
2. Dataset structure and quality assessment.
3. Numerical format correction and target standardisation.
4. Invalid measurement treatment and duplicate removal.
5. Stratified 80:20 and 70:30 train-test splitting.
6. Training-only exploratory data analysis.
7. Median imputation with missing value indicators.
8. Baseline Random Forest and XGBoost development.
9. Five-fold stratified cross-validation.
10. Randomised hyperparameter optimisation.
11. Held-out test evaluation.
12. Feature importance and permutation importance analysis.
13. Model reproducibility and implementation verification.

## Experimental Configuration

| Configuration | Value |
|---|---|
| Random state | 42 |
| Cross-validation | Stratified five-fold |
| Imputation | Median |
| Missing indicators | Enabled |
| Feature scaling | Not applied |
| Hyperparameter search | RandomizedSearchCV |
| Candidates per experiment | 8 |
| Total optimisation candidates | 32 |
| Optimisation cross-validation fits | 160 |
| Primary selection metric | ROC-AUC |

## Train-Test Configurations

| Split | Training records | Testing records |
|---|---:|---:|
| 80:20 | 614 | 154 |
| 70:30 | 537 | 231 |

## Baseline Cross-Validation Results

| Model | Split | Accuracy | Recall | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Random Forest | 80:20 | 0.7557 | 0.5563 | 0.6130 | 0.8111 |
| XGBoost | 80:20 | 0.7410 | 0.6029 | 0.6204 | 0.7764 |
| Random Forest | 70:30 | 0.7617 | 0.5401 | 0.6099 | 0.8141 |
| XGBoost | 70:30 | 0.7357 | 0.5667 | 0.5974 | 0.7781 |

## Optimised Cross-Validation Results

| Model | Split | Accuracy | Recall | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Random Forest | 80:20 | 0.7655 | 0.5329 | 0.6131 | 0.8326 |
| XGBoost | 80:20 | 0.7785 | 0.7056 | 0.6895 | 0.8329 |
| Random Forest | 70:30 | 0.7635 | 0.5398 | 0.6128 | 0.8309 |
| XGBoost | 70:30 | 0.7468 | 0.6632 | 0.6449 | 0.8280 |

## Final Held-Out Test Results

| Model | Split | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Random Forest Baseline | 80:20 | 0.7403 | 0.6400 | 0.5926 | 0.6154 | 0.8017 |
| Random Forest Optimised | 80:20 | 0.7208 | 0.6279 | 0.5000 | 0.5567 | 0.7906 |
| XGBoost Baseline | 80:20 | 0.7403 | 0.6400 | 0.5926 | 0.6154 | 0.8009 |
| XGBoost Optimised | 80:20 | 0.7468 | 0.6190 | 0.7222 | 0.6667 | 0.8083 |
| Random Forest Baseline | 70:30 | 0.7446 | 0.6618 | 0.5556 | 0.6040 | 0.8188 |
| Random Forest Optimised | 70:30 | 0.7229 | 0.6393 | 0.4815 | 0.5493 | 0.8228 |
| XGBoost Baseline | 70:30 | 0.7359 | 0.6351 | 0.5802 | 0.6065 | 0.7924 |
| XGBoost Optimised | 70:30 | 0.7489 | 0.6322 | 0.6790 | 0.6548 | 0.8285 |

## Preferred Model

The optimised XGBoost classifier with the 80:20 split was selected using cross-validation ROC-AUC.

| Evaluation metric | Result |
|---|---:|
| Validation ROC-AUC | 0.8329 |
| Test accuracy | 0.7468 |
| Test balanced accuracy | 0.7411 |
| Test precision | 0.6190 |
| Test recall | 0.7222 |
| Test specificity | 0.7600 |
| Test F1-score | 0.6667 |
| Test ROC-AUC | 0.8083 |
| Test average precision | 0.7112 |
| Test MCC | 0.4680 |

The optimised XGBoost 70:30 configuration achieved the highest observed test ROC-AUC. However, model preference was determined using cross-validation rather than test-based selection.

## Feature Importance

Permutation importance consistently identified Glucose, BMI and Age as the three leading predictors across both classifiers and split configurations.

Feature importance represents predictive contribution and does not establish clinical causation.

## Data Leakage Prevention

- Training and testing partitions are separated within each experiment.
- Median imputation is fitted within cross-validation training folds.
- Hyperparameter selection uses training data only.
- Exploratory analysis excludes both test partitions.
- Test results are not used for subsequent model optimisation.
- All eight original predictors are retained.

## Project Structure

    Diabetes_Prediction_MLNN/
        data/
            raw/
            processed/
        documentation/
        models/
        results/
            figures/
            metrics/
            tables/
        requirements.txt
        README.md
        .gitignore

The implementation notebook must be downloaded from Google Colab and included separately.

## Installation

Install the required Python dependencies:

    pip install -r requirements.txt

## Execution Instructions

1. Open the implementation notebook using Google Colab.
2. Select a Python runtime.
3. Execute notebook cells sequentially.
4. Upload the original assignment dataset when requested.
5. Complete data preparation and exploratory analysis.
6. Execute baseline model development and optimisation.
7. Complete final evaluation and interpretability.
8. Execute the implementation audit.
9. Generate the final project archive.

## Reproducibility

All fitted pipelines were saved using Joblib. Reloaded models reproduced their original predictions and probability scores.

Only load trusted Joblib model files.

## Implementation Verification

| Verification component | Result |
|---|---:|
| Previous validation checks passed | 107/107 |
| Final audit checks passed | 18/18 |
| Saved model reproduction checks | 10/10 |
| Result tables | 70 |
| Visualisations | 25 |
| Saved model files | 12 |
| Overall implementation audit | PASS |

## Limitations

- The dataset contains only 768 cleaned observations.
- Insulin and SkinThickness contain substantial missingness.
- Median imputation may reduce natural measurement variability.
- Hyperparameter exploration is limited to eight candidates per experiment.
- The two train-test configurations share observations.
- No independent external validation dataset was available.
- Probability calibration was not performed.
- The models are experimental and are not validated for clinical use.

## Generative AI Usage

This implementation was developed with assistance from ChatGPT.

An independent Claude implementation and evidence-based comparison are required separately. No Claude performance results are claimed in this project.

## Data Availability and Privacy

The original assignment dataset should not be publicly redistributed without permission.

Raw data, processed data, individual predictions and fitted models are excluded from GitHub tracking as a precaution.

## Conclusion

XGBoost demonstrated stronger overall classification performance following hyperparameter optimisation. Random Forest retained higher specificity but produced lower recall and F1-scores in the optimised configurations.

The results demonstrate the importance of systematic preprocessing, appropriate evaluation metrics, model regularisation and reproducible experimental design.
