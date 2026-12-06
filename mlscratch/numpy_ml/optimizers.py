"""Optimization algorithms implemented from scratch in NumPy.

First-order optimizers (``SGD``, ``Adam``) share one interface: ``step(params, grads)``
returns the updated parameter array and keeps any internal state (momentum, moments).
``newton_method`` is a damped second-order solver that takes gradient/Hessian callables.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


class SGD:
    """Stochastic gradient descent with optional (Nesterov) momentum and L2 weight decay."""

    def __init__(self, lr: float = 0.01, momentum: float = 0.0, nesterov: bool = False,
                 weight_decay: float = 0.0):
        if nesterov and momentum <= 0:
            raise ValueError("Nesterov momentum requires momentum > 0")
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.weight_decay = weight_decay
        self._velocity: Optional[np.ndarray] = None

    def step(self, params: np.ndarray, grads: np.ndarray) -> np.ndarray:
        g = grads + self.weight_decay * params if self.weight_decay else grads
        if self.momentum == 0.0:
            return params - self.lr * g
        if self._velocity is None:
            self._velocity = np.zeros_like(params)
        self._velocity = self.momentum * self._velocity + g
        update = g + self.momentum * self._velocity if self.nesterov else self._velocity
        return params - self.lr * update


class Adam:
    """Adam (Kingma & Ba, 2015) with bias-corrected first and second moment estimates."""

    def __init__(self, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self._m: Optional[np.ndarray] = None
        self._v: Optional[np.ndarray] = None
        self._t = 0

    def step(self, params: np.ndarray, grads: np.ndarray) -> np.ndarray:
        if self._m is None:
            self._m = np.zeros_like(params)
            self._v = np.zeros_like(params)
        self._t += 1
        self._m = self.beta1 * self._m + (1 - self.beta1) * grads
        self._v = self.beta2 * self._v + (1 - self.beta2) * grads ** 2
        m_hat = self._m / (1 - self.beta1 ** self._t)
        v_hat = self._v / (1 - self.beta2 ** self._t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def newton_method(grad: Callable[[np.ndarray], np.ndarray],
                  hess: Callable[[np.ndarray], np.ndarray],
                  x0: np.ndarray,
                  f: Optional[Callable[[np.ndarray], float]] = None,
                  tol: float = 1e-10, max_iter: int = 100,
                  ridge: float = 1e-12) -> Tuple[np.ndarray, int]:
    """Minimize a smooth function with Newton's method.

    If the objective ``f`` is supplied, a backtracking (Armijo) line search damps the step,
    which makes the method globally convergent on convex problems such as logistic regression.
    Returns ``(x, n_iter)``.
    """
    x = np.array(x0, dtype=float)
    eye = np.eye(x.size)
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        g = grad(x)
        if np.max(np.abs(g)) < tol:
            n_iter -= 1
            break
        H = hess(x)
        try:
            step = np.linalg.solve(H + ridge * eye, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        if f is not None:
            fx, slope = f(x), g @ step
            while f(x - t * step) > fx - 1e-4 * t * slope and t > 1e-12:
                t *= 0.5
        x = x - t * step
    return x, n_iter
