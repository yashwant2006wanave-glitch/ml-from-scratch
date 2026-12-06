"""Evaluate the from-scratch NumPy models against scikit-learn on several datasets.

Usage:  python scripts/evaluate_numpy.py        ->  results/numpy_results.{md,json}
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from sklearn import datasets as skd
from sklearn.linear_model import Lasso as SkLasso
from sklearn.linear_model import LogisticRegression as SkLogReg
from sklearn.linear_model import Ridge as SkRidge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC as SkSVC
from sklearn.tree import DecisionTreeClassifier as SkTreeC
from sklearn.tree import DecisionTreeRegressor as SkTreeR

from mlscratch.numpy_ml import Lasso, LogisticRegression, OneVsRest, Ridge
from mlscratch.numpy_ml.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlscratch.numpy_ml.svm import SVC, dual_objective, kernel_matrix

ROWS = []


def record(task, dataset, model, metric, ours, ref, extra="", fit_s=None):
    ROWS.append(dict(task=task, dataset=dataset, model=model, metric=metric, ours=float(ours),
                     sklearn=float(ref), abs_diff=float(abs(ours - ref)), extra=extra,
                     fit_seconds=None if fit_s is None else round(fit_s, 3)))


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def split(X, y, stratify=False):
    return train_test_split(X, y, test_size=0.3, random_state=0, stratify=y if stratify else None)


# ------------------------------------------------------------------------- regression
def eval_regression():
    sets = {
        "diabetes": skd.load_diabetes(return_X_y=True),
        "make_regression": skd.make_regression(500, 20, n_informative=8, noise=10.0, random_state=0),
        "friedman1": skd.make_friedman1(600, noise=1.0, random_state=0),
    }
    for name, (X, y) in sets.items():
        Xtr, Xte, ytr, yte = split(X, y)
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)

        def linear(label, ours, ref):
            o, t = timed(lambda: ours.fit(Ztr, ytr))
            r = ref.fit(Ztr, ytr)
            record("regression", name, label, "test R2", r2_score(yte, o.predict(Zte)),
                   r2_score(yte, r.predict(Zte)),
                   f"max|dcoef|={np.abs(o.coef_ - r.coef_).max():.2e}", t)

        linear("Ridge (closed form, alpha=1)", Ridge(alpha=1.0), SkRidge(alpha=1.0))
        linear("Ridge (Adam, alpha=1)", Ridge(alpha=1.0, solver="adam", lr=0.5, n_iter=3000), SkRidge(alpha=1.0))
        linear("Lasso (alpha=0.1)", Lasso(alpha=0.1), SkLasso(alpha=0.1, tol=1e-12, max_iter=100000))
        o, t = timed(lambda: DecisionTreeRegressor(max_depth=5, min_samples_leaf=5).fit(Xtr, ytr))
        r = SkTreeR(max_depth=5, min_samples_leaf=5, random_state=0).fit(Xtr, ytr)
        record("regression", name, "Decision tree (depth 5)", "test R2", r2_score(yte, o.predict(Xte)),
               r2_score(yte, r.predict(Xte)), f"nodes {o.node_count} vs {r.tree_.node_count}", t)


# ---------------------------------------------------------------- binary classification
def eval_binary():
    sets = {
        "breast_cancer": skd.load_breast_cancer(return_X_y=True),
        "make_moons": skd.make_moons(500, noise=0.3, random_state=0),
        "make_classification": skd.make_classification(600, 10, n_informative=5, random_state=0),
    }
    for name, (X, y) in sets.items():
        Xtr, Xte, ytr, yte = split(X, y, stratify=True)
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        acc = lambda m, A: float(np.mean(m.predict(A) == yte))

        for label, ours in [("Logistic (Newton, C=1)", LogisticRegression(C=1.0, solver="newton")),
                            ("Logistic (Adam, C=1)", LogisticRegression(C=1.0, solver="adam", lr=0.05, n_iter=2000))]:
            o, t = timed(lambda: ours.fit(Ztr, ytr))
            r = SkLogReg(C=1.0, tol=1e-12, max_iter=10000).fit(Ztr, ytr)
            record("binary", name, label, "test accuracy", acc(o, Zte), acc(r, Zte),
                   f"max|dcoef|={np.abs(o.coef_ - r.coef_[0]).max():.2e}", t)

        o, t = timed(lambda: DecisionTreeClassifier(max_depth=5).fit(Xtr, ytr))
        r = SkTreeC(max_depth=5, random_state=0).fit(Xtr, ytr)
        record("binary", name, "Decision tree (gini, depth 5)", "test accuracy", acc(o, Xte), acc(r, Xte),
               f"pred agreement={np.mean(o.predict(Xte) == r.predict(Xte)):.3f}", t)

        for solver in ("smo", "qp"):
            kw = dict(kernel="rbf", C=1.0)
            o, t = timed(lambda: SVC(solver=solver, tol=1e-5, **kw).fit(Ztr, ytr))
            r = SkSVC(gamma=o.gamma_, tol=1e-8, **kw).fit(Ztr, ytr)
            K = kernel_matrix(Ztr, Ztr, "rbf", o.gamma_)
            a_ref = np.zeros(len(ytr))
            a_ref[r.support_] = np.abs(r.dual_coef_[0])
            d_ref = dual_objective(a_ref, K, np.where(ytr == r.classes_[1], 1.0, -1.0))
            record("binary", name, f"SVM RBF ({solver.upper()} solver)", "test accuracy", acc(o, Zte), acc(r, Zte),
                   f"dual obj rel.diff={abs(o.dual_obj_ - d_ref) / abs(d_ref):.1e}; "
                   f"max|ddecision|={np.abs(o.decision_function(Zte) - r.decision_function(Zte)).max():.1e}", t)


# -------------------------------------------------------------------------- multiclass
def eval_multiclass():
    sets = {"iris": skd.load_iris(return_X_y=True), "wine": skd.load_wine(return_X_y=True),
            "digits": skd.load_digits(return_X_y=True)}
    for name, (X, y) in sets.items():
        Xtr, Xte, ytr, yte = split(X, y, stratify=True)
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        acc = lambda m, A: float(np.mean(m.predict(A) == yte))

        o, t = timed(lambda: OneVsRest(LogisticRegression(C=1.0)).fit(Ztr, ytr))
        r = OneVsRestClassifier(SkLogReg(C=1.0, tol=1e-10, max_iter=10000)).fit(Ztr, ytr)
        record("multiclass", name, "Logistic OvR (Newton, C=1)", "test accuracy", acc(o, Zte), acc(r, Zte),
               f"pred agreement={np.mean(o.predict(Zte) == r.predict(Zte)):.3f}", t)

        o, t = timed(lambda: DecisionTreeClassifier(max_depth=6).fit(Xtr, ytr))
        r = SkTreeC(max_depth=6, random_state=0).fit(Xtr, ytr)
        record("multiclass", name, "Decision tree (gini, depth 6)", "test accuracy", acc(o, Xte), acc(r, Xte),
               f"pred agreement={np.mean(o.predict(Xte) == r.predict(Xte)):.3f}", t)

        if name != "digits":  # OvR SMO on 1.3k samples x 10 classes is slow in pure Python; skip
            gamma = 1.0 / (Ztr.shape[1] * Ztr.var())
            o, t = timed(lambda: OneVsRest(SVC(kernel="rbf", C=1.0, gamma=gamma, solver="smo", tol=1e-4)).fit(Ztr, ytr))
            r = OneVsRestClassifier(SkSVC(kernel="rbf", C=1.0, gamma=gamma, tol=1e-6)).fit(Ztr, ytr)
            record("multiclass", name, "SVM RBF OvR (SMO)", "test accuracy", acc(o, Zte), acc(r, Zte),
                   f"pred agreement={np.mean(o.predict(Zte) == r.predict(Zte)):.3f}", t)


def to_markdown(rows):
    out = ["| Task | Dataset | Model | Metric | Ours | scikit-learn | \\|diff\\| | Notes | Fit (s) |",
           "|---|---|---|---|---:|---:|---:|---|---:|"]
    for r in rows:
        out.append(f"| {r['task']} | {r['dataset']} | {r['model']} | {r['metric']} | {r['ours']:.4f} | "
                   f"{r['sklearn']:.4f} | {r['abs_diff']:.4f} | {r['extra']} | {r['fit_seconds']} |")
    return "\n".join(out)


if __name__ == "__main__":
    for fn in (eval_regression, eval_binary, eval_multiclass):
        t = time.perf_counter()
        fn()
        print(f"{fn.__name__} done in {time.perf_counter() - t:.1f}s", flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "numpy_results.json"), "w") as f:
        json.dump(ROWS, f, indent=2)
    md = to_markdown(ROWS)
    with open(os.path.join(ROOT, "results", "numpy_results.md"), "w") as f:
        f.write(md + "\n")
    print(md)
    worst = max(ROWS, key=lambda r: r["abs_diff"])
    print(f"\nLargest metric gap vs scikit-learn: {worst['abs_diff']:.4f} "
          f"({worst['dataset']} / {worst['model']})")
