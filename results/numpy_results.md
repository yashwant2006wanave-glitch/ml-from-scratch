| Task | Dataset | Model | Metric | Ours | scikit-learn | \|diff\| | Notes | Fit (s) |
|---|---|---|---|---:|---:|---:|---|---:|
| regression | diabetes | Ridge (closed form, alpha=1) | test R2 | 0.3916 | 0.3916 | 0.0000 | max|dcoef|=8.79e-14 | 0.002 |
| regression | diabetes | Ridge (Adam, alpha=1) | test R2 | 0.3916 | 0.3916 | 0.0000 | max|dcoef|=3.34e-08 | 0.047 |
| regression | diabetes | Lasso (alpha=0.1) | test R2 | 0.3895 | 0.3895 | 0.0000 | max|dcoef|=3.73e-09 | 0.047 |
| regression | diabetes | Decision tree (depth 5) | test R2 | 0.1173 | 0.1204 | 0.0031 | nodes 51 vs 51 | 0.008 |
| regression | make_regression | Ridge (closed form, alpha=1) | test R2 | 0.9949 | 0.9949 | 0.0000 | max|dcoef|=4.26e-14 | 0.0 |
| regression | make_regression | Ridge (Adam, alpha=1) | test R2 | 0.9949 | 0.9949 | 0.0000 | max|dcoef|=1.30e-12 | 0.057 |
| regression | make_regression | Lasso (alpha=0.1) | test R2 | 0.9950 | 0.9950 | 0.0000 | max|dcoef|=2.13e-14 | 0.002 |
| regression | make_regression | Decision tree (depth 5) | test R2 | 0.3911 | 0.3911 | 0.0000 | nodes 55 vs 55 | 0.017 |
| regression | friedman1 | Ridge (closed form, alpha=1) | test R2 | 0.7428 | 0.7428 | 0.0000 | max|dcoef|=1.33e-15 | 0.0 |
| regression | friedman1 | Ridge (Adam, alpha=1) | test R2 | 0.7393 | 0.7428 | 0.0035 | max|dcoef|=3.84e-02 | 0.047 |
| regression | friedman1 | Lasso (alpha=0.1) | test R2 | 0.7448 | 0.7448 | 0.0000 | max|dcoef|=4.46e-14 | 0.001 |
| regression | friedman1 | Decision tree (depth 5) | test R2 | 0.6076 | 0.6076 | 0.0000 | nodes 55 vs 55 | 0.01 |
| binary | breast_cancer | Logistic (Newton, C=1) | test accuracy | 0.9591 | 0.9591 | 0.0000 | max|dcoef|=6.50e-07 | 0.004 |
| binary | breast_cancer | Logistic (Adam, C=1) | test accuracy | 0.9591 | 0.9591 | 0.0000 | max|dcoef|=6.50e-07 | 0.067 |
| binary | breast_cancer | Decision tree (gini, depth 5) | test accuracy | 0.9181 | 0.9123 | 0.0058 | pred agreement=0.994 | 0.019 |
| binary | breast_cancer | SVM RBF (SMO solver) | test accuracy | 0.9532 | 0.9532 | 0.0000 | dual obj rel.diff=6.1e-11; max|ddecision|=8.3e-06 | 0.058 |
| binary | breast_cancer | SVM RBF (QP solver) | test accuracy | 0.9532 | 0.9532 | 0.0000 | dual obj rel.diff=4.7e-15; max|ddecision|=1.7e-07 | 0.525 |
| binary | make_moons | Logistic (Newton, C=1) | test accuracy | 0.8200 | 0.8200 | 0.0000 | max|dcoef|=5.59e-10 | 0.001 |
| binary | make_moons | Logistic (Adam, C=1) | test accuracy | 0.8200 | 0.8200 | 0.0000 | max|dcoef|=5.61e-10 | 0.04 |
| binary | make_moons | Decision tree (gini, depth 5) | test accuracy | 0.8467 | 0.8467 | 0.0000 | pred agreement=1.000 | 0.001 |
| binary | make_moons | SVM RBF (SMO solver) | test accuracy | 0.9000 | 0.9000 | 0.0000 | dual obj rel.diff=3.1e-11; max|ddecision|=2.4e-05 | 0.073 |
| binary | make_moons | SVM RBF (QP solver) | test accuracy | 0.9000 | 0.9000 | 0.0000 | dual obj rel.diff=4.6e-15; max|ddecision|=4.4e-07 | 0.917 |
| binary | make_classification | Logistic (Newton, C=1) | test accuracy | 0.8944 | 0.8944 | 0.0000 | max|dcoef|=6.56e-09 | 0.001 |
| binary | make_classification | Logistic (Adam, C=1) | test accuracy | 0.8944 | 0.8944 | 0.0000 | max|dcoef|=6.56e-09 | 0.048 |
| binary | make_classification | Decision tree (gini, depth 5) | test accuracy | 0.8278 | 0.8222 | 0.0056 | pred agreement=0.994 | 0.007 |
| binary | make_classification | SVM RBF (SMO solver) | test accuracy | 0.8889 | 0.8889 | 0.0000 | dual obj rel.diff=2.9e-11; max|ddecision|=9.9e-06 | 0.085 |
| binary | make_classification | SVM RBF (QP solver) | test accuracy | 0.8889 | 0.8889 | 0.0000 | dual obj rel.diff=5.6e-15; max|ddecision|=1.9e-07 | 0.411 |
| multiclass | iris | Logistic OvR (Newton, C=1) | test accuracy | 0.8889 | 0.8889 | 0.0000 | pred agreement=1.000 | 0.002 |
| multiclass | iris | Decision tree (gini, depth 6) | test accuracy | 0.9556 | 0.9778 | 0.0222 | pred agreement=0.978 | 0.001 |
| multiclass | iris | SVM RBF OvR (SMO) | test accuracy | 0.9778 | 0.9778 | 0.0000 | pred agreement=1.000 | 0.026 |
| multiclass | wine | Logistic OvR (Newton, C=1) | test accuracy | 1.0000 | 1.0000 | 0.0000 | pred agreement=1.000 | 0.003 |
| multiclass | wine | Decision tree (gini, depth 6) | test accuracy | 0.8889 | 0.9444 | 0.0556 | pred agreement=0.870 | 0.003 |
| multiclass | wine | SVM RBF OvR (SMO) | test accuracy | 1.0000 | 1.0000 | 0.0000 | pred agreement=1.000 | 0.025 |
| multiclass | digits | Logistic OvR (Newton, C=1) | test accuracy | 0.9685 | 0.9685 | 0.0000 | pred agreement=1.000 | 0.112 |
| multiclass | digits | Decision tree (gini, depth 6) | test accuracy | 0.7778 | 0.7722 | 0.0056 | pred agreement=0.989 | 0.092 |
