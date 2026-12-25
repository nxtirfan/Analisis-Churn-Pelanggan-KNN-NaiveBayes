"""Leak-free customer churn benchmark using imblearn Pipeline inside StratifiedKFold CV.

Usage:
    python train_leakfree.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main() -> None:
    data_path = Path(__file__).parent / "data_ecommerce_customer_churn.csv"
    df = pd.read_csv(data_path)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Gaussian Naive Bayes (SMOTE strictly inside each CV fold)
    nb_pipe = ImbPipeline(
        [
            ("preprocess", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("clf", GaussianNB()),
        ]
    )
    nb_cv_acc = cross_val_score(nb_pipe, X_train, y_train, cv=cv, scoring="accuracy")
    nb_cv_f1 = cross_val_score(nb_pipe, X_train, y_train, cv=cv, scoring="f1")
    nb_pipe.fit(X_train, y_train)
    nb_pred = nb_pipe.predict(X_test)

    print("GaussianNB (leak-free SMOTE inside CV):")
    print(f"  CV Accuracy:   {nb_cv_acc.mean():.4f} +/- {nb_cv_acc.std():.4f}")
    print(f"  CV F1 (Churn): {nb_cv_f1.mean():.4f} +/- {nb_cv_f1.std():.4f}")
    print(
        f"  Test: Acc={accuracy_score(y_test, nb_pred):.4f}, "
        f"Prec={precision_score(y_test, nb_pred):.4f}, "
        f"Recall={recall_score(y_test, nb_pred):.4f}, "
        f"F1={f1_score(y_test, nb_pred):.4f}, "
        f"CM={confusion_matrix(y_test, nb_pred).tolist()}"
    )

    # 2. Tuned KNN (preprocessing + SMOTE strictly inside GridSearchCV folds)
    knn_pipe = ImbPipeline(
        [
            ("preprocess", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("clf", KNeighborsClassifier()),
        ]
    )
    param_grid = {
        "clf__n_neighbors": list(range(1, 21)),
        "clf__weights": ["uniform", "distance"],
        "clf__metric": ["euclidean", "manhattan"],
    }
    grid = GridSearchCV(knn_pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_knn = grid.best_estimator_
    knn_cv_acc = cross_val_score(best_knn, X_train, y_train, cv=cv, scoring="accuracy")
    knn_cv_f1 = cross_val_score(best_knn, X_train, y_train, cv=cv, scoring="f1")
    knn_pred = best_knn.predict(X_test)

    print("\nOptimized KNN (leak-free SMOTE inside CV):")
    print(f"  Best params:   {grid.best_params_}")
    print(f"  CV Accuracy:   {knn_cv_acc.mean():.4f} +/- {knn_cv_acc.std():.4f}")
    print(f"  CV F1 (Churn): {knn_cv_f1.mean():.4f} +/- {knn_cv_f1.std():.4f}")
    print(
        f"  Test: Acc={accuracy_score(y_test, knn_pred):.4f}, "
        f"Prec={precision_score(y_test, knn_pred):.4f}, "
        f"Recall={recall_score(y_test, knn_pred):.4f}, "
        f"F1={f1_score(y_test, knn_pred):.4f}, "
        f"CM={confusion_matrix(y_test, knn_pred).tolist()}"
    )


if __name__ == "__main__":
    main()
