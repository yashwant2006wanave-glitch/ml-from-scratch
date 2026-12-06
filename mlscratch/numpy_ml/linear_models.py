"""Ridge, Lasso and Logistic Regression implemented from scratch in NumPy.

Objectives are scaled to match scikit-learn so the solutions can be compared directly:

* Ridge:    ||y - Xw - b||^2 + alpha * ||w||^2
* Lasso:    1/(2n) ||y - Xw - b||^2 + alpha * ||w||_1
* Logistic: C * sum(log-loss) + 1/2 ||w||^2      (binary; intercept is never penalised)
"""
from __future__ import annotations

import numpy as np

from .optimizers import SGD, Adam, newton_method


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _minimize_first_order(grad_fn, theta0, n, solver, lr, n_iter, batch_size, momentum, seed):
    """Run (mini-batch) SGD or Adam. ``grad_fn(theta, idx)`` returns the gradient on rows ``idx``."""
    if solver == "sgd":
        opt = SGD(lr=lr, momentum=momentum)
    elif solver == "adam":
        opt = Adam(lr=lr)
    else:
        raise ValueError(f"unknown solver {solver!r}")
    rng = np.random.default_rng(seed)
    theta = np.array(theta0, dtype=float)
    for _ in range(n_iter):
        if batch_size is None or batch_size >= n:
            theta = opt.step(theta, grad_fn(theta, slice(None)))
        else:
            perm = rng.permutation(n)
            for s in range(0, n, batch_size):
                theta = opt.step(theta, grad_fn(theta, perm[s:s + batch_size]))
    return theta


class Ridge:
    """L2-regularised least squares. ``solver`` is 'closed' (normal equations), 'sgd' or 'adam'."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True, solver: str = "closed",
                 lr: float = 0.01, n_iter: int = 2000, batch_size=None, momentum: float = 0.9,
                 seed: int = 0):
        self.alpha, self.fit_intercept, self.solver = alpha, fit_intercept, solver
        self.lr, self.n_iter, self.batch_size = lr, n_iter, batch_size
        self.momentum, self.seed = momentum, seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        x_mean = X.mean(0) if self.fit_intercept else np.zeros(d)
        y_mean = y.mean() if self.fit_intercept else 0.0
        Xc, yc = X - x_mean, y - y_mean
        if self.solver == "closed":
            w = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(d), Xc.T @ yc)
        else:
            def grad(w, idx):
                Xb, yb = Xc[idx], yc[idx]
                return Xb.T @ (Xb @ w - yb) / Xb.shape[0] + self.alpha * w / n
            w = _minimize_first_order(grad, np.zeros(d), n, self.solver, self.lr, self.n_iter,
                                      self.batch_size, self.momentum, self.seed)
        self.coef_ = w
        self.intercept_ = float(y_mean - x_mean @ w)
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


class Lasso:
    """L1-regularised least squares solved by cyclic coordinate descent with soft-thresholding."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True, max_iter: int = 10000,
                 tol: float = 1e-10):
        self.alpha, self.fit_intercept = alpha, fit_intercept
        self.max_iter, self.tol = max_iter, tol

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        x_mean = X.mean(0) if self.fit_intercept else np.zeros(d)
        y_mean = y.mean() if self.fit_intercept else 0.0
        Xc, yc = X - x_mean, y - y_mean
        col_sq = (Xc ** 2).sum(0) / n
        w = np.zeros(d)
        r = yc.copy()  # residual y - Xw
        for it in range(1, self.max_iter + 1):
            max_delta = 0.0
            for j in range(d):
                if col_sq[j] == 0.0:
                    continue
                w_old = w[j]
                rho = Xc[:, j] @ r / n + col_sq[j] * w_old
                w_new = np.sign(rho) * max(abs(rho) - self.alpha, 0.0) / col_sq[j]
                if w_new != w_old:
                    r -= Xc[:, j] * (w_new - w_old)
                    w[j] = w_new
                    max_delta = max(max_delta, abs(w_new - w_old))
            if max_delta < self.tol:
                break
        self.n_iter_ = it
        self.coef_ = w
        self.intercept_ = float(y_mean - x_mean @ w)
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


class LogisticRegression:
    """Binary L2-regularised logistic regression.

    ``solver``: 'newton' (damped Newton / IRLS), 'sgd' or 'adam'.
    ``C`` is the inverse regularisation strength, with the same meaning as in scikit-learn.
    """

    def __init__(self, C: float = 1.0, fit_intercept: bool = True, solver: str = "newton",
                 lr: float = 0.1, n_iter: int = 2000, batch_size=None, momentum: float = 0.9,
                 tol: float = 1e-10, max_newton_iter: int = 100, seed: int = 0):
        self.C, self.fit_intercept, self.solver = C, fit_intercept, solver
        self.lr, self.n_iter, self.batch_size, self.momentum = lr, n_iter, batch_size, momentum
        self.tol, self.max_newton_iter, self.seed = tol, max_newton_iter, seed

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("LogisticRegression is binary; wrap it in OneVsRest for >2 classes")
        y01 = y_idx.astype(float)
        n, d = X.shape
        Xa = np.hstack([X, np.ones((n, 1))]) if self.fit_intercept else X
        lam = 1.0 / (self.C * n)
        pen = np.ones(Xa.shape[1])
        if self.fit_intercept:
            pen[-1] = 0.0  # never penalise the intercept

        def obj(th):
            z = Xa @ th
            return np.mean(np.logaddexp(0.0, z) - y01 * z) + 0.5 * lam * np.sum(pen * th ** 2)

        def grad(th, idx=slice(None)):
            Xb, yb = Xa[idx], y01[idx]
            return Xb.T @ (_sigmoid(Xb @ th) - yb) / Xb.shape[0] + lam * pen * th

        def hess(th):
            p = _sigmoid(Xa @ th)
            return (Xa * (p * (1 - p))[:, None]).T @ Xa / n + lam * np.diag(pen)

        th0 = np.zeros(Xa.shape[1])
        if self.solver == "newton":
            th, self.n_iter_ = newton_method(grad, hess, th0, f=obj, tol=self.tol,
                                             max_iter=self.max_newton_iter)
        else:
            th = _minimize_first_order(grad, th0, n, self.solver, self.lr, self.n_iter,
                                       self.batch_size, self.momentum, self.seed)
            self.n_iter_ = self.n_iter
        if self.fit_intercept:
            self.coef_, self.intercept_ = th[:-1], float(th[-1])
        else:
            self.coef_, self.intercept_ = th, 0.0
        self.loss_ = float(obj(th))
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p1 = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
