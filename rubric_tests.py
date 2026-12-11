import math
from sklearn.datasets import make_classification
from leakage_check import clean_cv_score, leaky_holdout_score
from training_stability_check import run_stable_training, run_unstable_training


def test_clean_cv_is_valid_probability_metric():
    X, y = make_classification(n_samples=400, n_features=10, random_state=42)
    leaky = leaky_holdout_score(X, y)
    clean = clean_cv_score(X, y)
    assert 0.0 <= leaky <= 1.0
    assert 0.0 <= clean <= 1.0


def test_stable_training_is_finite_and_reproducible():
    loss_a = run_stable_training(seed=42)
    loss_b = run_stable_training(seed=42)
    assert math.isfinite(loss_a)
    assert loss_a == loss_b


def test_unstable_training_flags_non_finite_or_high_loss():
    unstable_loss = run_unstable_training()
    assert math.isnan(unstable_loss) or math.isinf(unstable_loss) or unstable_loss > 0.5
