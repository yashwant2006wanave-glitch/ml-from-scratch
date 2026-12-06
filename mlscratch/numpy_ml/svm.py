"""Binary soft-margin kernel SVM with two from-scratch dual solvers.

Dual problem:   max_a  sum(a) - 1/2 a' Q a     s.t.  0 <= a_i <= C,  y'a = 0,   Q_ij = y_i y_j K_ij

* ``solver='smo'``: Platt's Sequential Minimal Optimization (two-variable analytic updates,
  maximal-|E1-E2| second-choice heuristic, cached error vector).
* ``solver='qp'``:  accelerated projected-gradient (FISTA with adaptive restart) on the full
  quadratic program; the feasible set {box, y'a = 0} is projected onto exactly by bisection.
"""
from __future__ import annotations

import numpy as np

def kernel_matrix(X, Y, kernel: str, gamma: float, degree: int = 3, coef0: float = 0.0):
    if kernel == "linear":
        return X @ Y.T
    if kernel == "poly":
        return (gamma * (X @ Y.T) + coef0) ** degree
    if kernel == "rbf":
        sq = (X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None, :] - 2.0 * X @ Y.T
        return np.exp(-gamma * np.maximum(sq, 0.0))
    raise ValueError(f"unknown kernel {kernel!r}")


def dual_objective(alpha, K, y) -> float:
    ay = alpha * y
    return float(alpha.sum() - 0.5 * ay @ K @ ay)


def _compute_bias(K, alpha, y, C, eps=1e-8) -> float:
    f = K @ (alpha * y)
    free = (alpha > eps) & (alpha < C - eps)
    if free.any():
        return float(np.mean(y[free] - f[free]))
    # No free support vectors: any b inside the KKT interval works; take its midpoint.
    pos, neg = y > 0, y < 0
    at0, atC = alpha <= eps, alpha >= C - eps
    lower, upper = [-np.inf], [np.inf]
    lower += list(1 - f[pos & at0]) + list(-1 - f[neg & atC])
    upper += list(1 - f[pos & atC]) + list(-1 - f[neg & at0])
    lo, hi = max(lower), min(upper)
    if np.isinf(lo):
        return float(hi)
    if np.isinf(hi):
        return float(lo)
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------------------------
# Solver 1: SMO
# ------------------------------------------------------------------------------------
def solve_smo(K, y, C, tol=1e-3, max_iter=100000, seed=0):
    n = len(y)
    rng = np.random.default_rng(seed)
    alpha = np.zeros(n)
    b = 0.0
    E = -y.astype(float)  # E_i = f(x_i) - y_i, with f = 0 initially
    eps, tau = 1e-12, 1e-12

    def take_step(i1, i2):
        nonlocal b
        if i1 == i2:
            return False
        a1, a2, y1, y2 = alpha[i1], alpha[i2], y[i1], y[i2]
        E1, E2 = E[i1], E[i2]
        if y1 != y2:
            L, H = max(0.0, a2 - a1), min(C, C + a2 - a1)
        else:
            L, H = max(0.0, a1 + a2 - C), min(C, a1 + a2)
        if L >= H:
            return False
        k11, k12, k22 = K[i1, i1], K[i1, i2], K[i2, i2]
        eta = max(k11 + k22 - 2.0 * k12, tau)  # tau guards the degenerate (eta <= 0) case
        a2n = float(np.clip(a2 + y2 * (E1 - E2) / eta, L, H))
        if abs(a2n - a2) < eps * (a2n + a2 + eps):
            return False
        a1n = a1 + y1 * y2 * (a2 - a2n)
        d1, d2 = y1 * (a1n - a1), y2 * (a2n - a2)
        b1 = b - E1 - d1 * k11 - d2 * k12
        b2 = b - E2 - d1 * k12 - d2 * k22
        if 0.0 < a1n < C:
            b_new = b1
        elif 0.0 < a2n < C:
            b_new = b2
        else:
            b_new = 0.5 * (b1 + b2)
        E[:] += d1 * K[i1] + d2 * K[i2] + (b_new - b)
        alpha[i1], alpha[i2], b = a1n, a2n, b_new
        return True

    def examine(i2):
        r2 = E[i2] * y[i2]
        if (r2 < -tol and alpha[i2] < C) or (r2 > tol and alpha[i2] > 0):
            nb = np.flatnonzero((alpha > 0) & (alpha < C))
            if len(nb) > 1:
                i1 = nb[np.argmax(np.abs(E[nb] - E[i2]))]
                if take_step(i1, i2):
                    return 1
            if len(nb) > 0:
                start = int(rng.integers(len(nb)))
                for k in range(len(nb)):
                    if take_step(nb[(start + k) % len(nb)], i2):
                        return 1
            start = int(rng.integers(n))
            for k in range(n):
                if take_step((start + k) % n, i2):
                    return 1
        return 0

    num_changed, examine_all, passes = 0, True, 0
    while (num_changed > 0 or examine_all) and passes < max_iter:
        passes += 1
        num_changed = 0
        if examine_all:
            for i in range(n):
                num_changed += examine(i)
        else:
            for i in np.flatnonzero((alpha > 0) & (alpha < C)):
                num_changed += examine(i)
        if examine_all:
            examine_all = False
        elif num_changed == 0:
            examine_all = True
    return alpha, passes


# ------------------------------------------------------------------------------------
# Solver 2: QP (accelerated projected gradient)
# ------------------------------------------------------------------------------------
def project_feasible(v, y, C, n_bisect=100):
    """Euclidean projection of ``v`` onto {a : 0 <= a <= C, y'a = 0} by bisection on the multiplier."""
    bound = np.max(np.abs(v)) + C + 1.0
    lo, hi = -bound, bound
    for _ in range(n_bisect):
        nu = 0.5 * (lo + hi)
        if y @ np.clip(v - nu * y, 0.0, C) > 0:
            lo = nu  # constraint residual is non-increasing in nu
        else:
            hi = nu
    return np.clip(v - 0.5 * (lo + hi) * y, 0.0, C)


def solve_qp(K, y, C, tol=1e-10, max_iter=50000):
    n = len(y)
    Q = (y[:, None] * y[None, :]) * K
    L = float(np.linalg.eigvalsh(Q)[-1])
    step = 1.0 / max(L, 1e-12)
    a = np.zeros(n)
    z, t = a.copy(), 1.0
    for it in range(1, max_iter + 1):
        a_new = project_feasible(z - step * (Q @ z - 1.0), y, C)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        if (z - a_new) @ (a_new - a) > 0:  # adaptive restart kills momentum oscillation
            t_new, z = 1.0, a_new
        else:
            z = a_new + ((t - 1.0) / t_new) * (a_new - a)
        converged = np.max(np.abs(a_new - a)) < tol
        a, t = a_new, t_new
        if converged:
            break
    return a, it


class SVC:
    def __init__(self, C: float = 1.0, kernel: str = "rbf", gamma="scale", degree: int = 3,
                 coef0: float = 0.0, solver: str = "smo", tol: float = 1e-3,
                 max_iter: int = 100000, seed: int = 0):
        self.C, self.kernel, self.gamma, self.degree, self.coef0 = C, kernel, gamma, degree, coef0
        self.solver, self.tol, self.max_iter, self.seed = solver, tol, max_iter, seed

    def _gamma_value(self, X):
        if self.gamma == "scale":
            return 1.0 / (X.shape[1] * X.var())
        if self.gamma == "auto":
            return 1.0 / X.shape[1]
        return float(self.gamma)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("SVC is binary; wrap it in OneVsRest for >2 classes")
        yy = np.where(np.asarray(y) == self.classes_[1], 1.0, -1.0)
        self.gamma_ = self._gamma_value(X)
        K = kernel_matrix(X, X, self.kernel, self.gamma_, self.degree, self.coef0)
        if self.solver == "smo":
            alpha, self.n_iter_ = solve_smo(K, yy, self.C, self.tol, self.max_iter, self.seed)
        elif self.solver == "qp":
            alpha, self.n_iter_ = solve_qp(K, yy, self.C, max_iter=self.max_iter)
        else:
            raise ValueError(f"unknown solver {self.solver!r}")
        self.intercept_ = _compute_bias(K, alpha, yy, self.C)
        sv = alpha > 1e-8
        self.alpha_ = alpha
        self.dual_obj_ = dual_objective(alpha, K, yy)
        self.support_ = np.flatnonzero(sv)
        self.support_vectors_ = X[sv]
        self.dual_coef_ = (alpha * yy)[sv]
        return self

    def decision_function(self, X):
        K = kernel_matrix(np.asarray(X, float), self.support_vectors_, self.kernel, self.gamma_,
                          self.degree, self.coef0)
        return K @ self.dual_coef_ + self.intercept_

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

        
