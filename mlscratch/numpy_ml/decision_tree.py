"""CART decision trees (classification and regression) implemented from scratch in NumPy.

Splits are found exhaustively: for every feature the samples are sorted once and the
impurity of every candidate threshold is computed with cumulative sums (O(n log n) per
feature per node). Thresholds are midpoints between consecutive distinct values, as in
scikit-learn, so fitted trees can be compared node-for-node.
"""
from __future__ import annotations

from typing import Optional

import numpy as np




class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value", "n_samples", "impurity")

    def __init__(self, value, n_samples, impurity):
        self.feature: Optional[int] = None
        self.threshold: Optional[float] = None
        self.left: Optional["_Node"] = None
        self.right: Optional["_Node"] = None
        self.value = value
        self.n_samples = n_samples
        self.impurity = impurity

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _gini(p: np.ndarray) -> np.ndarray:
    return 1.0 - np.sum(p ** 2, axis=-1)


def _entropy(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(p > 0, p * np.log2(p), 0.0), axis=-1)


class _BaseTree:
    def __init__(self, max_depth: Optional[int] = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    # ---- subclass hooks -------------------------------------------------------------
    def _leaf_value(self, y):  # pragma: no cover
        raise NotImplementedError

    def _node_impurity(self, y) -> float:  # pragma: no cover
        raise NotImplementedError

    def _child_impurities(self, ys, nl, nr):  # pragma: no cover
        """Weighted child impurity for every split position of the sorted targets ``ys``."""
        raise NotImplementedError

    # ---- fitting --------------------------------------------------------------------
    def _fit(self, X, y):
        X = np.asarray(X, float)
        self.n_features_in_ = X.shape[1]
        self._importances = np.zeros(self.n_features_in_)
        self._n_total = X.shape[0]
        self.tree_ = self._build(X, y, depth=0)
        total = self._importances.sum()
        self.feature_importances_ = self._importances / total if total > 0 else self._importances
        return self

    def _best_split(self, X, y, parent_imp):
        n, d = X.shape
        nl = np.arange(1, n)
        nr = n - nl
        size_ok = (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
        best_gain, best_j, best_thr = -np.inf, None, None
        for j in range(d):
            order = np.argsort(X[:, j], kind="stable")
            xs, ys = X[order, j], y[order]
            valid = (xs[1:] != xs[:-1]) & size_ok
            if not valid.any():
                continue
            weighted = self._child_impurities(ys, nl, nr)
            gain = np.where(valid, parent_imp - weighted, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                thr = 0.5 * (xs[i] + xs[i + 1])
                if thr == xs[i + 1]:  # float rounding: keep the split between the two values
                    thr = xs[i]
                best_gain, best_j, best_thr = gain[i], j, thr
        return best_j, best_thr, best_gain

    def _build(self, X, y, depth):
        n = X.shape[0]
        imp = self._node_impurity(y)
        node = _Node(self._leaf_value(y), n, imp)
        if ((self.max_depth is not None and depth >= self.max_depth)
                or n < self.min_samples_split or n < 2 * self.min_samples_leaf or imp <= 1e-12):
            return node
        j, thr, gain = self._best_split(X, y, imp)
        if j is None:
            return node
        mask = X[:, j] <= thr
        node.feature, node.threshold = j, thr
        self._importances[j] += n * gain / self._n_total
        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    # ---- inspection -----------------------------------------------------------------
    def _walk(self, node, depth=0):
        yield node, depth
        if not node.is_leaf:
            yield from self._walk(node.left, depth + 1)
            yield from self._walk(node.right, depth + 1)

    @property
    def node_count(self) -> int:
        return sum(1 for _ in self._walk(self.tree_))

    def get_depth(self) -> int:
        return max(d for _, d in self._walk(self.tree_))

    def get_n_leaves(self) -> int:
        return sum(1 for nd, _ in self._walk(self.tree_) if nd.is_leaf)

    # ---- prediction -----------------------------------------------------------------
    def _predict_values(self, X):
        X = np.asarray(X, float)
        out = [None] * X.shape[0]

        def route(node, idx):
            if idx.size == 0:
                return
            if node.is_leaf:
                for i in idx:
                    out[i] = node.value
                return
            go_left = X[idx, node.feature] <= node.threshold
            route(node.left, idx[go_left])
            route(node.right, idx[~go_left])

        route(self.tree_, np.arange(X.shape[0]))
        return np.array(out)


class DecisionTreeClassifier(_BaseTree):
    def __init__(self, criterion: str = "gini", max_depth=None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1):
        super().__init__(max_depth, min_samples_split, min_samples_leaf)
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        self.criterion = criterion

    def _impurity_fn(self):
        return _gini if self.criterion == "gini" else _entropy

    def _leaf_value(self, y):
        return np.bincount(y, minlength=self.n_classes_) / y.size

    def _node_impurity(self, y):
        return float(self._impurity_fn()(np.bincount(y, minlength=self.n_classes_) / y.size))

    def _child_impurities(self, ys, nl, nr):
        n = ys.size
        onehot = np.zeros((n, self.n_classes_))
        onehot[np.arange(n), ys] = 1.0
        left = np.cumsum(onehot, axis=0)[:-1]
        right = left[-1] + onehot[-1] - left  # total - left
        imp = self._impurity_fn()
        return (nl * imp(left / nl[:, None]) + nr * imp(right / nr[:, None])) / n

    def fit(self, X, y):
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        self.n_classes_ = len(self.classes_)
        return self._fit(X, y_idx)

    def predict_proba(self, X):
        return self._predict_values(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class DecisionTreeRegressor(_BaseTree):
    """Regression tree minimising squared error (variance reduction)."""

    def _leaf_value(self, y):
        return float(y.mean())

    def _node_impurity(self, y):
        return float(y.var())

    def _child_impurities(self, ys, nl, nr):
        n = ys.size
        cs, cs2 = np.cumsum(ys), np.cumsum(ys ** 2)
        s_l, s2_l = cs[:-1], cs2[:-1]
        s_r, s2_r = cs[-1] - s_l, cs2[-1] - s2_l
        sse_l = s2_l - s_l ** 2 / nl
        sse_r = s2_r - s_r ** 2 / nr
        return (sse_l + sse_r) / n  # = nl/n * var_l + nr/n * var_r

    def fit(self, X, y):
        return self._fit(X, np.asarray(y, float))

    def predict(self, X):
        return self._predict_values(X).astype(float)
