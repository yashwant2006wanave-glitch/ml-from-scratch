"""One-vs-rest wrapper so binary estimators (logistic regression, SVM) handle many classes."""
from __future__ import annotations

import copy

import numpy as np


class OneVsRest:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.estimators_ = []
        for c in self.classes_:
            est = copy.deepcopy(self.estimator)
            est.fit(X, (np.asarray(y) == c).astype(int))
            self.estimators_.append(est)
        return self

    def decision_function(self, X):
        return np.column_stack([e.decision_function(X) for e in self.estimators_])

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]
