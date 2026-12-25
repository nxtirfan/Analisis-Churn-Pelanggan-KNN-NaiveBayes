# E-Commerce Customer Churn Prediction (KNN & Naive Bayes)

Classification benchmark predicting e-commerce customer churn using **Gaussian Naive Bayes** and **GridSearchCV-tuned K-Nearest Neighbors (KNN)** with **SMOTE** resampling inside a leak-free `imblearn.pipeline.Pipeline`.

## Dataset
- `data_ecommerce_customer_churn.csv`: **`3,941` rows, `11` columns** (target: `Churn`, held-out stratified test split: `789` samples — `654` non-churn, `135` churn).
- Missing numeric values (`Tenure`, `WarehouseToHome`, `DaySinceLastOrder`) imputed with median; categoricals (`PreferedOrderCat`, `MaritalStatus`) one-hot encoded; numerical features scaled with `StandardScaler`.

## Pipeline (`train_leakfree.py`)
All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) and **SMOTE** oversampling are wrapped inside `imblearn.pipeline.Pipeline` and fit **strictly inside each `StratifiedKFold(5)` training fold** — eliminating data leakage during cross-validation and `GridSearchCV` hyperparameter tuning.

```bash
pip install scikit-learn imbalanced-learn pandas numpy
python train_leakfree.py
```

The original exploratory Google Colab notebook is kept as `Analisis_Prediktif_Churn_Pelanggan_KNN_dan_Naive_Bayes.ipynb` for historical reference.

## Verified Leak-Free Results (Held-out Test Set, `n = 789`)

| Model | Test Accuracy | Churn Precision | Churn Recall | Churn F1-Score | CV Accuracy | CV F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Bayes (`GaussianNB`) | 0.6185 | 0.2935 | **0.8741** | 0.4395 | 0.6190 ± 0.0240 | 0.4346 ± 0.0229 |
| **Optimized KNN** | **0.9189** | **0.7795** | 0.7333 | **0.7557** | 0.9131 ± 0.0133 | 0.7550 ± 0.0358 |

- **Best KNN params (`GridSearchCV`, F1 scoring):** `metric='euclidean'`, `n_neighbors=1`, `weights='uniform'`.
- **Confusion matrices (`test n = 789`):**
  - `GaussianNB`: `[[370, 284], [17, 118]]` (high churn recall, low precision)
  - `Optimized KNN`: `[[626, 28], [36, 99]]` (`64` misclassified of `789`)

### Leakage Fix Impact (Before → After)
Moving imputation, scaling, and SMOTE strictly inside CV folds closed the inflated CV-to-test F1 gap completely:
- `GaussianNB` CV F1 vs Test F1: `0.7641 → 0.4449` (leaked) vs **`0.4346 → 0.4395`** (leak-free)
- `Optimized KNN` CV F1 vs Test F1: `0.9637 → 0.7518` (leaked) vs **`0.7550 → 0.7557`** (leak-free)
