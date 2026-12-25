# E-Commerce Customer Churn Prediction (KNN & Naive Bayes)

Classification benchmark predicting e-commerce customer churn using **Gaussian Naive Bayes** and **GridSearchCV-tuned K-Nearest Neighbors (KNN)** with **SMOTE** resampling to handle class imbalance.

## Dataset
- `data_ecommerce_customer_churn.csv`: **`3,941` rows, `11` columns** (target: `Churn`, held-out stratified test split: `789` samples — `654` non-churn, `135` churn).
- Missing numeric values (`Tenure`, `WarehouseToHome`, `DaySinceLastOrder`) imputed with median; categoricals one-hot encoded; numerical features scaled with `StandardScaler`.

## Pipeline
1. Exploratory data analysis (class imbalance, feature correlations, outliers).
2. Median imputation, one-hot encoding, stratified 80/20 split, and `StandardScaler`.
3. **SMOTE** oversampling to balance churn vs. non-churn training samples.
4. Model training & tuning: `GaussianNB` baseline vs. `KNN` (`GridSearchCV` best params: `metric='manhattan'`, `n_neighbors=1`, `weights='uniform'`).

## Results (Held-out Test Set, `n = 789`)

| Model | Test Accuracy | Churn Recall | Churn F1-Score | CV Accuracy | CV F1-Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive Bayes (`GaussianNB`) | 0.6299 | **0.8667** | 0.4449 | 0.7405 ± 0.0277 | 0.7641 ± 0.0100 |
| **Optimized KNN** | **0.9138** | 0.7630 | **0.7518** | 0.9029 ± 0.0109 | 0.9637 ± 0.0056 |

Optimized KNN misclassified `68` of `789` test observations.

> **Methodological note:** Cross-validation scores above were computed on the SMOTE-resampled training split, which explains why `n_neighbors=1` scored `0.9637` CV F1 versus `0.7518` on the untouched test set. Moving SMOTE strictly inside an `imblearn` CV pipeline is the planned improvement to eliminate oversampling leakage during tuning.
