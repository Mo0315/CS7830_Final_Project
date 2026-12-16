# Model Parsimony and Predictive Generalization in Breast Cancer Classification

### A Comparative Study of Logistic Regression and Random Forest

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Task](https://img.shields.io/badge/Task-Binary%20Classification-green)

**Author:** Mohamed Marzougue  
**Institution:** Wright State University  
**Course:** CS 7830 — Machine Learning, Final Project

## 1. Project Overview

This project investigates the relationship between model complexity, feature selection, and predictive generalization in breast cancer classification. It compares a regularized linear model, Logistic Regression (LR), with a tree-based ensemble, Random Forest (RF), using the Breast Cancer Wisconsin (Diagnostic) dataset.

Rather than focusing exclusively on classification accuracy, the study examines whether a simpler model using fewer features can achieve comparable or better predictive performance than a more complex model.

## 2. Research Objectives

- Compare Logistic Regression and Random Forest under a common evaluation protocol.
- Investigate the effect of Sequential Forward Selection (SFS) on predictive performance.
- Evaluate the impact of hyperparameter tuning and model complexity.
- Analyze training–validation gaps and potential overfitting.
- Interpret model predictions using feature importance, regression coefficients, and error analysis.
- Investigate how dataset characteristics may explain differences between the two algorithms.

## 3. Dataset

The [Breast Cancer Wisconsin (Diagnostic) dataset](https://doi.org/10.24432/C5DW2B) is loaded directly from scikit-learn.

| Characteristic | Value |
|---|---:|
| Total observations | 569 |
| Numerical features | 30 |
| Benign tumors (class 0) | 357 |
| Malignant tumors (class 1) | 212 |
| Training samples | 455 |
| Test samples | 114 |
| Missing values | 0 |
| Duplicate feature rows | 0 |

The features describe cell nuclei extracted from digitized images of fine needle aspirates, including radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.

## 4. Methodology

### Exploratory Data Analysis

- Data quality assessment and class distribution
- Descriptive statistics and feature-scale analysis
- Skewness and class-conditional distributions
- Outlier detection using the interquartile range (IQR)
- Pearson correlation and feature redundancy analysis

Detailed exploratory analysis is performed on the training set. Plausible zero measurements and outliers are retained.

### Model Development

Both algorithms are developed through three experimental stages:

| Stage | Description |
|---|---|
| M1 — Baseline | Train using all 30 features and baseline hyperparameters. |
| M2 — Feature selection | Evaluate SFS subsets of 5, 10, and 15 features. |
| M3 — Hyperparameter tuning | Apply grid search to the better baseline or feature-selection configuration. |

### Evaluation Protocol

- Stratified 80/20 train–test split
- Identical stratified five-fold cross-validation splits for all development models
- Internal five-fold cross-validation for Sequential Forward Selection
- Standardization for Logistic Regression; raw features for Random Forest
- Applicable preprocessing and feature selection refitted within cross-validation folds
- Mean cross-validation F1-score as the model-selection criterion
- Final evaluation on a held-out test set
- Random seed: `42`

Evaluation metrics include accuracy, precision, recall, specificity, F1-score, and ROC-AUC. Malignancy is treated as the positive class.

## 5. Experimental Results

### Cross-Validation Performance

| Configuration | Logistic Regression F1 | Random Forest F1 |
|---|---:|---:|
| Baseline — 30 features | 0.964 | 0.952 |
| SFS — 5 features | 0.952 | 0.934 |
| SFS — 10 features | **0.971** | 0.944 |
| SFS — 15 features | 0.967 | 0.950 |
| Hyperparameter tuning | **0.971** | **0.961** |

### Final Test-Set Performance

| Metric | Logistic Regression (SFS-10) | Random Forest (Tuned) |
|---|---:|---:|
| Number of features | **10** | 30 |
| Accuracy | **98.25%** | 97.37% |
| Precision | 100% | 100% |
| Recall | **95.24%** | 92.86% |
| Specificity | 100% | 100% |
| F1-score | **0.9756** | 0.9630 |
| ROC-AUC | **0.9987** | 0.9904 |
| False negatives | **2** | 3 |
| False positives | 0 | 0 |

### Selected Model Configurations

**Logistic Regression**

- Sequential Forward Selection: 10 features
- L2 regularization, `C=1`
- Solver: `lbfgs`
- Maximum iterations: `1000`

**Random Forest**

- All 30 features
- `n_estimators=100`
- `max_depth=None`
- `min_samples_leaf=1`
- `max_features=0.5`

## 6. Key Findings

- Logistic Regression achieved comparable or slightly better performance using 66.7% fewer features than the selected Random Forest.
- SFS improved Logistic Regression's mean CV F1 from 0.964 to 0.971, but none of the tested reduced subsets improved Random Forest over its baseline.
- Hyperparameter tuning retained the default regularization strength for Logistic Regression and improved Random Forest's CV F1 from 0.952 to 0.961.
- Random Forest achieved a training F1 of 1.0 and exhibited a larger training–validation gap, suggesting possible overfitting.
- Size, concavity, and texture measurements were among the most influential predictors.
- The test-set difference corresponds to only one additional correctly classified malignant tumor. No statistical superiority is established.

## 7. Model Interpretation and Diagnostics

The notebook includes:

- Feature distributions and Pearson correlation heatmap
- Feature-selection ablation study
- Hyperparameter validation curves
- Confusion matrices and ROC curves
- Learning curves
- False-negative and false-positive analysis
- Permutation feature importance
- Logistic Regression coefficient analysis
- Reconstructed L-BFGS optimization trajectory

## 8. Installation and Reproduction

Clone the repository:

```bash
git clone https://github.com/Mo0315/CS7830_Final_Project.git
cd CS7830_Final_Project
```

Install the dependencies (Python 3.12.6 was used in the original experiments):

```bash
python -m pip install numpy==2.1.1 pandas==2.2.3 scikit-learn==1.5.2 matplotlib==3.9.2 seaborn==0.13.2 notebook
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the project's `.ipynb` file and run all cells in order. No separate dataset download is required.

The main experimental workflow took approximately 40 minutes in the original 12-core CPU environment, excluding separately generated diagnostics. Runtime may vary depending on hardware.

## 9. Limitations and Future Work

- Limited sample size and a single-center dataset.
- No external validation or formal statistical comparison between models.
- Development CV scores may be optimistic because they are also used for model selection.
- Correlated predictors complicate interpretation of coefficients and feature importance.
- Feature selection and hyperparameter tuning were performed sequentially rather than jointly.
- The classification threshold was fixed at 0.5.

Future work could investigate decision-threshold optimization, repeated stratified cross-validation, joint feature and hyperparameter optimization, and validation on independent datasets.

## 10. Conclusion

Under the experimental protocol used in this study, a regularized linear model achieved slightly better observed predictive performance than a tuned tree-based ensemble while using substantially fewer features. The results highlight the importance of considering model parsimony, dataset characteristics, interpretability, and generalization rather than assuming that greater model complexity necessarily leads to better predictions.

This project is intended for academic and research purposes and is not a clinically validated diagnostic tool.

## References

- [Breast Cancer Wisconsin (Diagnostic) — UCI Machine Learning Repository](https://doi.org/10.24432/C5DW2B)
- [Breiman (2001), Random Forests](https://doi.org/10.1023/A:1010933404324)
- [Guyon and Elisseeff (2003), An Introduction to Variable and Feature Selection](https://www.jmlr.org/papers/v3/guyon03a.html)
- [Cawley and Talbot (2010), On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html)
- [Scikit-learn documentation](https://scikit-learn.org/1.5/)

## Author

**Mohamed Marzougue** — Graduate Student in Data Science, Wright State University

[GitHub](https://github.com/Mo0315) | [Project Repository](https://github.com/Mo0315/CS7830_Final_Project)
