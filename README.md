# ML Failure and Evaluation Audit

Small, self-contained benchmarks illustrating common machine learning engineering failure modes alongside deterministic reference fixes and automated evaluation checks.

## Included Checks
- **`leakage_check.py`**: Compares preprocessing data leakage (fitting `StandardScaler` prior to `train_test_split`) against leak-free scaling inside `StratifiedKFold` cross-validation.
- **`training_stability_check.py`**: Compares unstable PyTorch optimization (unnormalized inputs, overly large learning rate, missing `eval()` mode) against normalized inputs, gradient clipping, and deterministic seeding.
- **`rubric_tests.py`**: Automated `pytest` grading checks verifying finite loss, deterministic reproducibility across runs, and valid metric bounds.

## Quickstart
```bash
pip install -r requirements.txt
python leakage_check.py
python training_stability_check.py
pytest -v
