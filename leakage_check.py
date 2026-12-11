import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def leaky_holdout_score(X: np.ndarray, y: np.ndarray) -> float:
    """Incorrectly scales features on the full dataset before splitting."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return float(accuracy_score(y_test, preds))


def clean_cv_score(X: np.ndarray, y: np.ndarray) -> float:
    """Fits scaling inside each CV fold to avoid test/validation leakage."""
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    return float(np.mean(scores))


if __name__ == "__main__":
    X, y = make_classification(
        n_samples=600,
        n_features=12,
        n_informative=5,
        random_state=42,
    )
    print(f"Leaky holdout accuracy: {leaky_holdout_score(X, y):.4f}")
    print(f"Clean 5-fold CV accuracy: {clean_cv_score(X, y):.4f}")
