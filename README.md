# Diabetes Prediction Using Random Forest and XGBoost: A Comparative Evaluation of ChatGPT and Claude

## 1. Project Overview

This project presents a comparative machine learning investigation into diabetes prediction using Random Forest and Extreme Gradient Boosting (XGBoost). Two independent implementations were developed using ChatGPT and Claude to evaluate their effectiveness in dataset preprocessing, exploratory data analysis, model development, hyperparameter optimisation, performance evaluation and reproducibility.

The project emphasises data quality, prevention of data leakage, reliable experimental evaluation, efficient use of generative artificial intelligence and critical interpretation of machine learning results.

## 2. Project Objectives

- Inspect and correct inconsistent numerical formats.
- Handle missing, malformed and invalid clinical observations.
- Maximise the utilisation of available patient records.
- Conduct comprehensive exploratory data analysis.
- Implement Random Forest and XGBoost classifiers.
- Compare 80:20 and 70:30 stratified train-test splits.
- Perform hyperparameter optimisation.
- Evaluate classification performance using appropriate metrics.
- Compare ChatGPT and Claude implementations.
- Identify methodological strengths, limitations and challenges.
- Ensure experimental reproducibility.

## 3. Repository Structure

The recommended repository organisation is:

```text
MLNN-Diabetes-Prediction/
│
├── README.md
├── MLNN_ChatGPT_Implementation.ipynb
├── MLNN_Claude_Implementation.ipynb
│
├── Diabetes_Prediction_ChatGPT/
│   ├── data/
│   ├── results/
│   ├── models/
│   ├── documentation/
│   ├── requirements.txt
│   └── README.md
│
├── diabetes_ml_project_release_Claude/
│   ├── data/
│   ├── outputs/
│   ├── requirements.txt
│   └── README.md
│
└── Evidence/
    ├── MLNN_ChatGPT_Evidence.pdf
    └── MLNN_Claude_Evidence.pdf
```

The individual implementation directories contain their respective experimental outputs, visualisations, documentation and supporting reproducibility materials.

## 4. Dataset Description

Dataset: `MLNN_assignment_data_2026A.xlsx`

The dataset contains eight clinical predictor variables and one binary classification target.

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Blood glucose concentration |
| BloodPressure | Blood pressure measurement |
| SkinThickness | Skinfold thickness |
| Insulin | Insulin concentration |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes hereditary risk indicator |
| Age | Patient age |
| Outcome | Binary diabetes classification |

### Dataset Summary

| Characteristic | Value |
|---|---:|
| Initially loaded rows | 777 |
| Embedded header rows | 1 |
| Original patient records | 776 |
| Duplicate records removed | 8 |
| Final patient records | 768 |
| Dataset retention | 98.97% |
| Predictor variables | 8 |
| Negative cases | 500 |
| Positive cases | 268 |
| Negative class proportion | 65.10% |
| Positive class proportion | 34.90% |

The target variable was standardised into two classes:

- 0: Negative diabetes outcome
- 1: Positive diabetes outcome

## 5. Development Environment

Both implementations were developed and executed using Google Colab.

| Component | Version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.4.6 |
| Pandas | 2.2.3 |
| Scikit-learn | 1.6.1 |
| XGBoost | 3.4.1 |
| Matplotlib | 3.10.0 |
| Seaborn | 0.13.2 |
| OpenPyXL | 3.1.5 |
| Random State | 42 |

### Technologies Used

- Python
- Google Colab
- Jupyter Notebook
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- OpenPyXL
- Joblib
- GitHub

## 6. Research Methodology

The experimental workflow consists of the following stages:

1. Environment verification.
2. Dataset loading and integrity assessment.
3. Header and column name standardisation.
4. Numerical format correction.
5. Target variable standardisation.
6. Missing and invalid value identification.
7. Duplicate record removal.
8. Exploratory data analysis.
9. Stratified train-test partitioning.
10. Baseline model implementation.
11. Hyperparameter optimisation.
12. Held-out model evaluation.
13. Comparative performance analysis.
14. Model interpretation.
15. Documentation and reproducibility verification.

## 7. Data Preprocessing

Both implementations address data quality issues identified within the original Excel dataset.

The preprocessing procedures include:

- Correction of embedded column headers.
- Standardisation of predictor names.
- Removal of unnecessary quotation marks.
- Correction of decimal comma formats.
- Extraction of numerical values from measurement strings.
- Conversion of textual numerical representations.
- Standardisation of inconsistent outcome labels.
- Identification of physiologically invalid measurements.
- Removal of duplicate records.
- Treatment of missing observations.
- Median imputation with missingness indicators.
- Preservation of valid zero-pregnancy observations.
- Prevention of data leakage through training-fitted preprocessing.

Preprocessing transformations requiring statistical estimation were fitted using training data rather than the complete dataset.

## 8. Exploratory Data Analysis

Exploratory data analysis was conducted to investigate dataset characteristics, feature relationships and potential classification challenges.

The analysis includes:

- Missing-value distributions.
- Class imbalance visualisation.
- Numerical feature distributions.
- Descriptive statistical analysis.
- Pearson correlation matrices.
- Feature relationships with diabetes outcomes.
- Outlier and distribution analysis.
- Univariate discrimination analysis.
- Feature importance visualisation.

The exploratory analysis identified glucose, BMI and age as important predictors of diabetes outcomes. Insulin and skin thickness exhibited substantial missingness, requiring careful interpretation and treatment.

## 9. Machine Learning Models

### 9.1 Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees using bootstrap sampling and random feature selection.

The algorithm reduces prediction variance and supports nonlinear classification while providing robustness against individual decision tree overfitting.

The optimisation process considered parameters including:

- Number of estimators.
- Maximum tree depth.
- Minimum samples required for splitting.
- Minimum samples per leaf.
- Maximum feature selection.
- Class weighting.

### 9.2 XGBoost

XGBoost is a gradient boosting algorithm that constructs decision trees sequentially to minimise prediction errors.

Regularisation, learning-rate control and tree complexity restrictions were employed to improve generalisation.

The optimisation process considered parameters including:

- Number of estimators.
- Maximum tree depth.
- Learning rate.
- Subsample ratio.
- Column sampling ratio.
- Minimum child weight.
- L1 and L2 regularisation.
- Positive class weighting.

## 10. Experimental Configuration

Two stratified train-test split configurations were evaluated.

| Split | Training Records | Testing Records |
|---|---:|---:|
| 80:20 | 614 | 154 |
| 70:30 | 537 | 231 |

Both implementations employed random state 42 and five-fold stratified cross-validation for the principal model optimisation experiments.

Stratification preserved approximately consistent class proportions across training and testing subsets.

## 11. Hyperparameter Optimisation

Hyperparameter optimisation was performed independently for both machine learning algorithms.

| Configuration | ChatGPT | Claude |
|---|---|---|
| Search candidates per optimisation | 8 | 15 |
| Cross-validation folds | 5 | 5 |
| Principal optimisation metric | ROC-AUC | Average Precision |
| Missing-value handling | Median and indicators | Median and indicators; native handling comparison |
| Additional validation | Baseline and generalisation analysis | Repeated splits and bootstrap analysis |

The different optimisation objectives and search budgets provide useful methodological comparisons but limit direct attribution of performance differences solely to the generative AI tools.

## 12. Evaluation Metrics

The following metrics were used to assess classification performance:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- Specificity
- F1-score
- Receiver Operating Characteristic Area Under the Curve (ROC-AUC)
- Average Precision (AP)
- Matthews Correlation Coefficient (MCC)
- Confusion Matrix

Additional evaluation procedures included probability-based metrics, generalisation assessment, feature importance and uncertainty analysis where applicable.

Recall is particularly relevant because false-negative diabetes predictions may have important clinical consequences. F1-score provides a balance between precision and recall, while ROC-AUC and average precision assess discrimination across prediction thresholds.

## 13. Experimental Results

### 13.1 Optimised Model Performance

The following results represent the rounded held-out performance values reported for the optimised models.

| AI Tool | Model | Split | Accuracy | Recall | F1-score | ROC-AUC | AP |
|---|---|---|---:|---:|---:|---:|---:|
| ChatGPT | Random Forest | 80:20 | 0.721 | 0.500 | 0.557 | 0.791 | 0.648 |
| ChatGPT | XGBoost | 80:20 | 0.747 | 0.722 | 0.667 | 0.808 | 0.711 |
| ChatGPT | Random Forest | 70:30 | 0.723 | 0.481 | 0.549 | 0.823 | 0.719 |
| ChatGPT | XGBoost | 70:30 | 0.749 | 0.679 | 0.655 | 0.828 | 0.745 |
| Claude | Random Forest | 80:20 | 0.753 | 0.741 | 0.678 | 0.815 | 0.702 |
| Claude | XGBoost | 80:20 | 0.734 | 0.796 | 0.677 | 0.818 | 0.706 |
| Claude | Random Forest | 70:30 | 0.745 | 0.679 | 0.651 | 0.829 | 0.734 |
| Claude | XGBoost | 70:30 | 0.736 | 0.642 | 0.630 | 0.832 | 0.730 |

### 13.2 Highest Observed Performance

| Metric | AI Tool | Model | Split | Result |
|---|---|---|---|---:|
| Accuracy | Claude | Random Forest | 80:20 | 75.3% |
| Recall | Claude | XGBoost | 80:20 | 79.6% |
| F1-score | Claude | Random Forest | 80:20 | 67.8% |
| ROC-AUC | Claude | XGBoost | 70:30 | 83.2% |
| Average Precision | ChatGPT | XGBoost | 70:30 | 74.5% |

### 13.3 Performance Interpretation

ChatGPT-assisted XGBoost achieved stronger F1-score and average precision than its corresponding optimised Random Forest models.

Claude-assisted implementations achieved higher ROC-AUC values across the matched tuned configurations. However, ChatGPT-assisted XGBoost achieved the highest average precision in the 70:30 experiment.

The results demonstrate that model superiority depends on the selected evaluation metric, train-test partition, optimisation objective and classification threshold.

Small performance differences should not be interpreted as conclusive evidence of statistical superiority.

## 14. Generated Visualisations

The implementation notebooks and supporting output directories provide visual evidence of the experimental process.

Generated visualisations include:

- Missing-value comparison charts.
- Class distribution charts.
- Feature distribution histograms.
- Correlation heatmaps.
- Baseline model comparison charts.
- Hyperparameter optimisation comparisons.
- Confusion matrices.
- ROC curves.
- Precision-recall curves.
- Repeated-split performance distributions.
- Feature importance charts.
- Generalisation analysis visualisations.

The figures support transparent interpretation of preprocessing decisions, model performance and experimental findings.

## 15. Comparative Evaluation of Generative AI Tools

| Evaluation Area | ChatGPT | Claude |
|---|---|---|
| Dataset modification | Structured numerical recovery and preprocessing | Detailed format and invalid-value auditing |
| Dataset retention | 98.97% | 98.97% |
| Exploratory analysis | Training-focused exploratory analysis | Broader descriptive dataset analysis |
| Model implementation | Efficient baseline and optimisation workflow | Extensive comparative validation workflow |
| Hyperparameter optimisation | Smaller search budget | Larger search budget |
| Performance evaluation | Strong discrimination and generalisation analysis | Extensive uncertainty and threshold analysis |
| Reproducibility | Structured documentation and saved outputs | Structured documentation and saved outputs |

Both generative AI tools produced functional machine learning workflows with different methodological strengths.

ChatGPT provided a comparatively streamlined implementation with training-focused exploratory analysis and efficient optimisation.

Claude provided more extensive validation through repeated train-test splits, bootstrap confidence intervals and threshold analysis.

The comparison does not establish universal superiority of either generative AI tool because their experimental configurations were not identical.

## 16. Generative AI Prompting Strategy

The implementation process followed a progressive, output-driven prompting strategy.

The principal prompting requirements included:

- One executable code block at a time.
- Clearly defined implementation objectives.
- Consistent random state configuration.
- Prevention of data leakage.
- Preservation of valid dataset information.
- Use of actual execution outputs.
- Avoidance of simulated experimental results.
- Avoidance of unnecessary repeated operations.
- Clear documentation and reproducibility.

The initial prompts were formulated in original wording rather than reproducing the assignment brief.

Subsequent prompts used actual execution outputs to guide further development and validation.

The associated ChatGPT and Claude conversation PDFs provide evidence of prompts, generated code, execution outputs and development decisions.

## 17. Challenges and Critical Insights

The principal challenges encountered during the investigation included:

- Inconsistent numerical formats.
- Embedded measurement units.
- Mixed target representations.
- Missing clinical measurements.
- Invalid physiological observations.
- Duplicate patient records.
- Moderate class imbalance.
- Potential model overfitting.
- Sensitivity to train-test partitioning.
- Differences between optimisation objectives.
- Computational requirements of hyperparameter searches.

The investigation demonstrated that improved cross-validation performance does not necessarily guarantee improved held-out performance.

The findings also highlight the importance of independently reviewing AI-generated preprocessing rules, statistical interpretations and implementation decisions.

## 18. Installation and Execution

### 18.1 Prerequisites

The following resources are required:

- Google Colab or a compatible Python environment.
- The original assignment Excel dataset.
- Both implementation notebooks.
- Required Python libraries.

### 18.2 Install Dependencies

Use the requirements file supplied with the corresponding implementation.

```bash
pip install -r requirements.txt
```

Alternatively, the principal dependencies can be installed using:

```bash
pip install numpy pandas scikit-learn xgboost matplotlib seaborn openpyxl joblib
```

### 18.3 Execute the ChatGPT Implementation

1. Open Google Colab.
2. Upload `MLNN_ChatGPT_Implementation.ipynb`.
3. Connect to a Python runtime.
4. Execute the notebook cells sequentially.
5. Upload `MLNN_assignment_data_2026A.xlsx` when prompted.
6. Allow all preprocessing, training and evaluation stages to complete.
7. Review the generated figures, tables, models and documentation.

### 18.4 Execute the Claude Implementation

1. Open Google Colab.
2. Upload `MLNN_Claude_Implementation.ipynb`.
3. Connect to a Python runtime.
4. Execute the notebook cells sequentially.
5. Upload `MLNN_assignment_data_2026A.xlsx` when prompted.
6. Allow all optimisation and validation experiments to complete.
7. Review the generated outputs and supporting evidence.

Both notebooks should be executed independently in fresh runtime environments to avoid interference between project variables and generated files.

## 19. Reproducibility

The following measures support experimental reproducibility:

- Fixed random state of 42.
- Recorded software environment versions.
- Documented preprocessing procedures.
- Stratified train-test partitioning.
- Saved model configurations.
- Saved performance tables.
- Saved visualisations.
- Documented dependency requirements.
- Independent implementation notebooks.
- Supporting execution records.
- Generative AI conversation evidence.

Minor numerical differences may occur across hardware configurations, software versions and parallel execution environments.

Independent reproduction requires access to the original assignment dataset and the appropriate software dependencies.

## 20. Ethical Considerations

This project was conducted for academic machine learning investigation.

The following ethical considerations apply:

- Responsible handling of clinical information.
- Protection of potentially sensitive patient data.
- Transparent disclosure of generative AI assistance.
- Accurate reporting of experimental findings.
- Avoidance of fabricated or simulated performance results.
- Recognition of potential algorithmic bias.
- Recognition of limitations in clinical generalisation.

The original dataset should not be publicly redistributed unless appropriate permission has been obtained.

The developed models are intended exclusively for educational and research purposes. They have not been clinically validated and must not be used for medical diagnosis or treatment decisions.

## 21. Research Limitations

The investigation has several limitations:

- Relatively small clinical dataset.
- Substantial missingness in certain predictors.
- Absence of independent external clinical validation.
- Potential sensitivity to preprocessing assumptions.
- Differences in hyperparameter search budgets.
- Differences in optimisation metrics between implementations.
- Limited demographic fairness assessment.
- Potential optimism arising from model and threshold selection.
- Dependence on the quality of the supplied dataset.

Future investigations could incorporate external validation, nested cross-validation, probability calibration, systematic fairness assessment and identical experimental budgets across generative AI tools.

## 22. Generative AI Usage Declaration

ChatGPT and Claude were used to support code generation, implementation planning, debugging, data analysis, visualisation and documentation.

The generated code was executed within Google Colab, and the reported experimental results were obtained from the implementation outputs.

Generative AI assistance was critically reviewed throughout the development process. The student remains responsible for the accuracy, interpretation and academic integrity of the submitted work.

Supporting conversation records are provided as separate evidence PDFs.

## 23. Conclusion

This project successfully implements and compares Random Forest and XGBoost classifiers through two independent generative AI-assisted workflows.

Both implementations demonstrate effective dataset recovery, comprehensive exploratory analysis, hyperparameter optimisation and classification performance evaluation.

Claude demonstrated strengths in uncertainty assessment, repeated validation and ROC-AUC performance, while ChatGPT demonstrated strengths in streamlined implementation, training-focused analysis and average precision.

The findings establish that generative AI can support machine learning development, but reliable outcomes depend on appropriate experimental design, independent verification, critical interpretation and transparent documentation.

## 24. Academic Information

- Institution: University of Hertfordshire
- Assessment: Machine Learning and Neural Networks Coursework
- Academic Year: 2026–2027
- Assessment Type: Individual Coursework
- Assignment Weighting: 40%
- Development Platform: Google Colab
- Programming Language: Python
- Generative AI Tools: ChatGPT and Claude

## 25. References

- Scikit-learn Documentation: https://scikit-learn.org/stable/
- XGBoost Documentation: https://xgboost.readthedocs.io/
- Pandas Documentation: https://pandas.pydata.org/docs/
- NumPy Documentation: https://numpy.org/doc/
- Matplotlib Documentation: https://matplotlib.org/stable/
- Google Colab: https://colab.research.google.com/

Additional academic references are provided in the accompanying comparative analysis report.

## 26. Usage Notice

This repository has been developed for academic assessment and educational research.

The implementation, documentation and experimental findings should not be interpreted as clinically validated medical advice or a production-ready healthcare diagnostic system.

All dataset usage remains subject to the original data provider's permissions and applicable university requirements.
