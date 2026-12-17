# Diabetes outcome prediction with Random Forest and XGBoost

A reproducible machine learning project that predicts a binary diabetes outcome from eight clinical predictors, developed in Google Colab. Every random operation uses seed 42.

This project is for coursework and research demonstration. It is not a clinical tool and has not been externally validated.

## Data and cleaning

Source file: `data/raw/MLNN_assignment_data_2026A.xlsx` (sheet `Data`). The real column names were found in the first data row and were promoted to the header. This left 776 records.

Cleaning rules (each step is logged in `outputs/tables/`):

- Quote characters were removed, decimal commas were converted to decimal points, and unit suffixes (mg/dL, mmHg, kg/m2) were removed after checking that each suffix belonged to its own column.
- The placeholders `?` and `missing` were set to missing. The word `zero` in Insulin was set to 0.
- Twelve spellings of the target label were mapped to 0 and 1.
- Eight exact duplicates were removed after conversion, leaving 768 rows (500 negative, 268 positive).
- Invalid values were set to missing, not deleted: BloodPressure of -999 (9 cells) and zeros (33), zeros in Glucose (5), BMI (10), SkinThickness (227) and Insulin (363), and Age values of -25 and 500. Zeros in Pregnancies are valid. A SkinThickness value of 99 is isolated but was retained.
- After treatment 300 rows (39.06 percent) are complete. Insulin is missing in 53.39 percent of rows and SkinThickness in 29.56 percent.
- Imputation happens only inside the modelling pipeline, fitted on training data only.

## Methods

- Stratified 80:20 and 70:30 train-test splits (seed 42), saved in `data/processed/`.
- Random Forest and XGBoost with class weighting handled inside the models. The imputation strategy (native missing-value handling or median imputation with missing indicators) was searched together with the model parameters.
- Randomised search with 15 candidates and 5-fold stratified cross-validation on each training portion. PR-AUC was the refit metric, and ROC-AUC, F1, balanced accuracy and Brier score were also recorded.
- Decision threshold chosen from out-of-fold training predictions by maximising a 5-point smoothed F1.
- Test uncertainty from a bootstrap with 1000 resamples. The two split ratios were compared with 30 repeated stratified splits per ratio and fixed hyperparameters.
- Final model chosen by a rule fixed in advance: the highest mean PR-AUC over the repeated splits, pooled over both ratios. It was then refitted on all rows.

## Results

Final configuration: `XGBoost`, decision threshold 0.51.

Out-of-fold performance on all 768 rows. The hyperparameters were tuned on part of the same rows, so this estimate is slightly optimistic.

| metric | estimate (95% bootstrap interval) |
| --- | --- |
| roc_auc | 0.833 [0.803, 0.861] |
| pr_auc | 0.712 [0.650, 0.774] |
| brier | 0.165 [0.151, 0.179] |
| f1 | 0.688 [0.644, 0.730] |
| recall | 0.776 [0.724, 0.824] |
| precision | 0.617 [0.564, 0.670] |
| specificity | 0.742 [0.703, 0.780] |
| balanced_accuracy | 0.759 [0.727, 0.791] |
| mcc | 0.498 [0.436, 0.560] |
| accuracy | 0.754 [0.723, 0.784] |

Out-of-fold estimate and original held-out test results of the same model:

| source | threshold | roc_auc | pr_auc | brier | f1 | recall | precision | specificity | mcc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| out-of-fold, all 768 rows | 0.510 | 0.833 | 0.712 | 0.165 | 0.688 | 0.776 | 0.617 | 0.742 | 0.498 |
| held-out test, split 80_20 | 0.490 | 0.818 | 0.706 | 0.174 | 0.672 | 0.796 | 0.581 | 0.690 | 0.464 |
| held-out test, split 70_30 | 0.440 | 0.832 | 0.730 | 0.162 | 0.667 | 0.728 | 0.615 | 0.753 | 0.466 |

Repeated stratified splits, mean and standard deviation over 30 splits per ratio at fixed hyperparameters:

| ratio | model | roc_auc_mean | roc_auc_std | pr_auc_mean | pr_auc_std | brier_mean | brier_std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 70_30 | RandomForest | 0.8290 | 0.0216 | 0.7199 | 0.0342 | 0.1626 | 0.0107 |
| 70_30 | XGBoost | 0.8306 | 0.0212 | 0.7272 | 0.0332 | 0.1659 | 0.0109 |
| 80_20 | RandomForest | 0.8425 | 0.0223 | 0.7258 | 0.0483 | 0.1558 | 0.0108 |
| 80_20 | XGBoost | 0.8447 | 0.0221 | 0.7340 | 0.0462 | 0.1585 | 0.0105 |

Paired Random Forest minus XGBoost differences on the held-out test sets (bootstrap intervals):

| split | metric | rf_minus_xgb | lo | hi | interval_contains_zero |
| --- | --- | --- | --- | --- | --- |
| 80_20 | roc_auc | -0.0028 | -0.0202 | 0.0141 | True |
| 80_20 | pr_auc | -0.0045 | -0.0410 | 0.0301 | True |
| 80_20 | brier | -0.0047 | -0.0126 | 0.0024 | True |
| 70_30 | roc_auc | -0.0033 | -0.0128 | 0.0065 | True |
| 70_30 | pr_auc | 0.0033 | -0.0183 | 0.0283 | True |
| 70_30 | brier | 0.0016 | -0.0035 | 0.0063 | True |

Every interval contains zero, so the two models are statistically tied on these data. XGBoost was chosen by the pre-declared rule. The 80:20 ratio scored slightly higher than 70:30 in the repeated splits, but the differences are smaller than the split-to-split standard deviations.

Permutation importance on the held-out test sets ranks Glucose first in all four settings, followed by BMI and Age. BloodPressure and SkinThickness show no detectable contribution. Correlated predictors and heavy imputation of Insulin can dilute importance values (`outputs/tables/10_permutation_importance.csv`).

## Limitations

- Small dataset (768 rows) with wide uncertainty intervals.
- No untouched hold-out exists for the final model refitted on all rows. The out-of-fold estimate is slightly optimistic, and the repeated-split comparison is also slightly optimistic and not independent across repeats.
- Impossible zeros were treated as missing and imputed. Age values of -25 and 500 were set to missing, not corrected.
- The threshold maximises F1. A clinical use case might need a different balance between sensitivity and specificity.
- No external validation.

## Reproducing the results

1. Open Google Colab and run the notebook cells in order (Steps 1 to 11). Step 1 asks for `MLNN_assignment_data_2026A.xlsx`.
2. Package versions used are in `requirements.txt` and `outputs/logs/environment_info.json`. For a local run, install them with `pip install -r requirements.txt`.
3. `outputs/tables/11_reproducibility_checks.csv` records the determinism checks, and `outputs/logs/file_manifest.csv` holds SHA-256 checksums of all files.

Predictions with the saved final model:

```
python predict.py input.csv output.csv
```

The input needs the eight predictor columns named as in `outputs/models/final_config.json`. Impossible zeros and out-of-range ages are set to missing, as in training.

## Environment used

- python: 3.13.18
- platform: Linux-6.6.159+-x86_64-with-glibc2.39
- numpy: 2.4.6
- pandas: 2.2.3
- scikit-learn: 1.6.1
- xgboost: 3.4.1
- matplotlib: 3.10.0
- seaborn: 0.13.2
- openpyxl: 3.1.5
- random_seed: 42

## Repository structure

- `data/raw/` original workbook and the copy as loaded
- `data/processed/` typed, treated and split datasets
- `outputs/tables/` all result tables
- `outputs/figures/` all figures
- `outputs/models/` tuned pipelines, final model and configuration
- `outputs/logs/` environment information and file checksums
- `predict.py`, `requirements.txt`, `.gitignore`

Tables:

- `01_initial_dtypes.csv`
- `01_initial_missing_summary.csv`
- `02_cell_format_classification.csv`
- `02_column_name_mapping.csv`
- `02_exact_duplicate_rows.csv`
- `02_missing_after_header_fix.csv`
- `02_raw_outcome_values.csv`
- `02_unit_and_text_tokens.csv`
- `03_numeric_conversion_log.csv`
- `03_outcome_distribution.csv`
- `03_outcome_label_mapping.csv`
- `03_removed_duplicate_rows.csv`
- `03_typed_data_describe.csv`
- `03_zero_counts.csv`
- `04_above_upper_limit_rows.csv`
- `04_candidate_limit_violations.csv`
- `04_extreme_values.csv`
- `04_nan_rate_by_outcome.csv`
- `04_negative_value_rows.csv`
- `04_zero_cooccurrence.csv`
- `04_zero_rate_by_outcome.csv`
- `05_conversion_summary.csv`
- `05_invalid_value_audit_log.csv`
- `05_missing_before_after.csv`
- `05_missing_percent_by_outcome.csv`
- `05_rows_by_missing_count.csv`
- `05_treated_describe.csv`
- `06_class_balance.csv`
- `06_insulin_skin_missing_overlap.csv`
- `06_missingness_vs_outcome.csv`
- `06_spearman_correlation.csv`
- `06_univariate_comparison.csv`
- `07_baseline_results.csv`
- `07_baseline_test_probabilities.csv`
- `07_split_verification.csv`
- `08_all_cv_results.csv`
- `08_best_cv_summary.csv`
- `08_cv_results_RandomForest_70_30.csv`
- `08_cv_results_RandomForest_80_20.csv`
- `08_cv_results_XGBoost_70_30.csv`
- `08_cv_results_XGBoost_80_20.csv`
- `08_imputation_effect_cv.csv`
- `08_tuned_test_probabilities.csv`
- `08_tuned_test_results.csv`
- `08_tuned_vs_baseline.csv`
- `09_bootstrap_ci.csv`
- `09_oof_probabilities_train.csv`
- `09_paired_model_difference.csv`
- `09_repeated_split_ratio_difference.csv`
- `09_repeated_split_results.csv`
- `09_repeated_split_summary.csv`
- `09_selected_thresholds.csv`
- `09_test_results_two_thresholds.csv`
- `09_threshold_grid_oof.csv`
- `10_final_oof_performance.csv`
- `10_final_oof_probabilities.csv`
- `10_final_summary.csv`
- `10_final_threshold_grid.csv`
- `10_permutation_importance.csv`
- `11_predict_script_check.csv`
- `11_reproducibility_checks.csv`

Figures:

- `05_fig1_distributions_before.png`
- `05_fig2_distributions_after.png`
- `05_fig3_conversions_by_reason.png`
- `05_fig4_missingness_summary.png`
- `05_fig5_missingness_map.png`
- `05_fig6_missing_by_outcome.png`
- `06_fig1_class_balance.png`
- `06_fig2_distributions_by_outcome.png`
- `06_fig3_boxplots_by_outcome.png`
- `06_fig4_spearman_correlation.png`
- `06_fig5_univariate_auc.png`
- `07_fig1_split_stratification.png`
- `07_fig2_baseline_curves.png`
- `07_fig3_baseline_test_metrics.png`
- `07_fig4_baseline_cv_roc_auc.png`
- `08_fig1_search_ranked_candidates.png`
- `08_fig2_imputation_effect.png`
- `08_fig3_tuned_vs_baseline.png`
- `08_fig4_tuned_curves.png`
- `08_fig5_confusion_matrices.png`
- `09_fig1_threshold_curves.png`
- `09_fig2_confusion_selected_threshold.png`
- `09_fig3_bootstrap_intervals.png`
- `09_fig4_reliability_curves.png`
- `09_fig5_repeated_split_comparison.png`
- `10_fig1_final_threshold.png`
- `10_fig2_final_oof_curves.png`
- `10_fig3_final_confusion_and_separation.png`
- `10_fig4_selection_evidence.png`
- `10_fig5_permutation_importance.png`

## Data note

Confirm that you may redistribute the dataset before publishing it. If not, remove `data/raw/` and keep the cleaning logs.
