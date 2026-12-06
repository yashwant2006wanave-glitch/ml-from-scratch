"""Numerical-correctness tests: decision trees and SVM solvers vs scikit-learn.

Tree validation note
--------------------
Fully grown trees end in tiny nodes where several features give *exactly* the same gain, and
scikit-learn breaks such ties randomly (its feature importances on iris change with the seed).
Asserting "identical trees" is therefore the wrong test for real data. Instead we check, at every
node of scikit-learn's tree (following scikit-learn's own partitions):

* the node impurity equals ours,
* the best split gain we find equals the gain of the split scikit-learn chose,
* we stop (make a leaf) exactly where scikit-learn does.

Exact equality of predictions / node counts / feature importances is asserted only where ties
cannot occur: depth-limited trees on continuous random data.
"""
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC as SkSVC
from sklearn.tree import DecisionTreeClassifier as SkTreeC
from sklearn.tree import DecisionTreeRegressor as SkTreeR

from mlscratch.numpy_ml.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlscratch.numpy_ml.svm import SVC, dual_objective, kernel_matrix, project_feasible

CLF_DATA = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}


def f32(X):
    """scikit-learn casts X to float32 internally; feed both implementations identical values."""
    return np.asarray(X).astype(np.float32).astype(float)


def assert_splits_match_sklearn(ours, sk, X, y_enc):
    t = sk.tree_
    X32 = X.astype(np.float32)
    stack = [(0, 0, np.arange(len(X)))]
    while stack:
        sid, depth, idx = stack.pop()
        n, yn = len(idx), y_enc[idx]
        left, right = t.children_left[sid], t.children_right[sid]
        imp = ours._node_impurity(yn)
        assert abs(imp - t.impurity[sid]) < 1e-9 * max(1.0, abs(imp)), f"impurity differs at node {sid}"
        can_split = (not (ours.max_depth is not None and depth >= ours.max_depth)
                     and n >= ours.min_samples_split and n >= 2 * ours.min_samples_leaf and imp > 1e-12)
        j, gain = None, None
        if can_split:
            j, _, gain = ours._best_split(X[idx], yn, imp)
        if left == -1:  # scikit-learn made a leaf
            assert not (can_split and j is not None), f"scikit-learn stopped at node {sid}, we would split"
            continue
        assert can_split and j is not None, f"we would stop at node {sid}, scikit-learn splits"
        sk_gain = t.impurity[sid] - (t.n_node_samples[left] * t.impurity[left]
                                     + t.n_node_samples[right] * t.impurity[right]) / n
        assert abs(gain - sk_gain) < 1e-9 * max(1.0, abs(gain)), f"split gain differs at node {sid}"
        m = X32[idx, t.feature[sid]] <= t.threshold[sid]
        stack.append((left, depth + 1, idx[m]))
        stack.append((right, depth + 1, idx[~m]))


@pytest.mark.parametrize("name", list(CLF_DATA))
@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("max_depth", [None, 3])
def test_tree_classifier_every_split_matches_sklearn(name, criterion, max_depth):
    X, y = CLF_DATA[name](return_X_y=True)
    X = f32(X)
    ours = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth).fit(X, y)
    ref = SkTreeC(criterion=criterion, max_depth=max_depth, random_state=0).fit(X, y)
    assert_splits_match_sklearn(ours, ref, X, np.searchsorted(ours.classes_, y))
    # NB: no predictions-equality assert here. Equal-gain splits on different features/partitions
    # make fully-tied nodes diverge, so predictions can legitimately differ on real data.


def test_tree_min_samples_constraints_match_sklearn():
    X, y = load_breast_cancer(return_X_y=True)
    X = f32(X)
    ours = DecisionTreeClassifier(min_samples_split=10, min_samples_leaf=5).fit(X, y)
    ref = SkTreeC(min_samples_split=10, min_samples_leaf=5, random_state=0).fit(X, y)
    assert_splits_match_sklearn(ours, ref, X, y)
    assert ours.tree_.n_samples == ref.tree_.n_node_samples[0]


@pytest.mark.parametrize("name,floor", [("iris", 0.90), ("wine", 0.85), ("breast_cancer", 0.90)])
def test_tree_classifier_train_test_split(name, floor):
    """Splits match scikit-learn on a train split, and the tree generalises sensibly.

    Held-out accuracy is *not* compared to scikit-learn's: equal-gain splits (ties) can generalise
    differently by a few samples, so only a sanity floor is asserted.
    """
    X, y = CLF_DATA[name](return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(f32(X), y, test_size=0.3, random_state=0, stratify=y)
    ours = DecisionTreeClassifier(max_depth=5).fit(Xtr, ytr)
    ref = SkTreeC(max_depth=5, random_state=0).fit(Xtr, ytr)
    assert_splits_match_sklearn(ours, ref, Xtr, np.searchsorted(ours.classes_, ytr))
    assert (ours.predict(Xte) == yte).mean() >= floor


@pytest.fixture(scope="module")
def tie_free():
    rng = np.random.default_rng(0)
    X = f32(rng.normal(size=(300, 6)))
    y_clf = (X[:, 0] + 0.5 * X[:, 1] ** 2 + rng.normal(scale=0.3, size=300) > 0.5).astype(int)
    y_reg = X[:, 0] * 2 + np.sin(X[:, 1] * 3) + rng.normal(scale=0.2, size=300)
    return X, y_clf, y_reg


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("max_depth", [3, 4])
def test_tree_classifier_exact_match_on_tie_free_data(tie_free, criterion, max_depth):
    X, y, _ = tie_free
    ours = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth).fit(X, y)
    ref = SkTreeC(criterion=criterion, max_depth=max_depth, random_state=0).fit(X, y)
    assert np.array_equal(ours.predict(X), ref.predict(X))
    assert np.allclose(ours.predict_proba(X), ref.predict_proba(X))
    assert ours.node_count == ref.tree_.node_count and ours.get_depth() == ref.get_depth()
    assert ours.get_n_leaves() == ref.get_n_leaves()
    assert np.allclose(ours.feature_importances_, ref.feature_importances_, atol=1e-8)
    assert ours.tree_.feature == ref.tree_.feature[0]
    assert np.isclose(ours.tree_.threshold, ref.tree_.threshold[0], rtol=1e-6)


@pytest.mark.parametrize("max_depth", [3, 5])
def test_tree_regressor_exact_match_on_tie_free_data(tie_free, max_depth):
    X, _, y = tie_free
    ours = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=2).fit(X, y)
    ref = SkTreeR(max_depth=max_depth, min_samples_leaf=2, random_state=0).fit(X, y)
    assert np.allclose(ours.predict(X), ref.predict(X))
    assert ours.node_count == ref.tree_.node_count
    assert np.allclose(ours.feature_importances_, ref.feature_importances_, atol=1e-8)


@pytest.mark.parametrize("max_depth", [None, 4])
def test_tree_regressor_every_split_matches_sklearn_on_diabetes(max_depth):
    X, y = load_diabetes(return_X_y=True)  # heavily tied features: exercises tie handling
    X = f32(X)
    ours = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=3).fit(X, y)
    ref = SkTreeR(max_depth=max_depth, min_samples_leaf=3, random_state=0).fit(X, y)
    assert_splits_match_sklearn(ours, ref, X, y)


def test_tree_learns_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 5, float)
    y = np.array([0, 1, 1, 0] * 5)
    assert (DecisionTreeClassifier().fit(X, y).predict(X) == y).all()


def test_projection_is_feasible_and_idempotent():
    rng = np.random.default_rng(0)
    y = np.where(rng.random(40) > 0.5, 1.0, -1.0)
    p = project_feasible(rng.normal(size=40) * 3, y, C=2.0)
    assert p.min() >= 0 and p.max() <= 2.0 and abs(y @ p) < 1e-9
    assert np.allclose(project_feasible(p, y, 2.0), p, atol=1e-9)


# ------------------------------------------------------------------------------- SVM
@pytest.fixture(scope="module")
def svm_data():
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    return X[:200], y[:200], X[200:300], y[200:300]


SVM_CASES = [
    dict(kernel="linear", C=1.0),
    dict(kernel="rbf", C=1.0, gamma=0.02),
    dict(kernel="rbf", C=10.0, gamma=0.01),
    dict(kernel="poly", C=1.0, gamma=0.02, degree=3, coef0=1.0),
]


def sk_dual(ref, X, y):
    """Dual objective of scikit-learn's solution, evaluated with our own formula."""
    K = kernel_matrix(X, X, ref.kernel, ref._gamma, ref.degree, ref.coef0)
    alpha = np.zeros(len(y))
    alpha[ref.support_] = np.abs(ref.dual_coef_[0])
    return dual_objective(alpha, K, np.where(y == ref.classes_[1], 1.0, -1.0))


@pytest.mark.parametrize("params", SVM_CASES)
def test_svm_smo_matches_sklearn(svm_data, params):
    Xtr, ytr, Xte, _ = svm_data
    ours = SVC(solver="smo", tol=1e-6, **params).fit(Xtr, ytr)
    ref = SkSVC(tol=1e-8, **params).fit(Xtr, ytr)
    assert np.isclose(ours.dual_obj_, sk_dual(ref, Xtr, ytr), rtol=1e-4)
    assert np.allclose(ours.decision_function(Xte), ref.decision_function(Xte), atol=5e-3)
    assert np.array_equal(ours.predict(Xte), ref.predict(Xte))
    assert abs(len(ours.support_) - len(ref.support_)) <= 2


@pytest.mark.parametrize("params", SVM_CASES)
def test_svm_qp_matches_sklearn(svm_data, params):
    Xtr, ytr, Xte, _ = svm_data
    ours = SVC(solver="qp", **params).fit(Xtr, ytr)
    ref = SkSVC(tol=1e-8, **params).fit(Xtr, ytr)
    assert np.isclose(ours.dual_obj_, sk_dual(ref, Xtr, ytr), rtol=1e-4)
    assert np.allclose(ours.decision_function(Xte), ref.decision_function(Xte), atol=5e-3)
    assert np.array_equal(ours.predict(Xte), ref.predict(Xte))


def test_smo_and_qp_agree_with_each_other(svm_data):
    Xtr, ytr, Xte, _ = svm_data
    a = SVC(solver="smo", kernel="rbf", gamma=0.02, tol=1e-6).fit(Xtr, ytr)
    b = SVC(solver="qp", kernel="rbf", gamma=0.02).fit(Xtr, ytr)
    assert np.isclose(a.dual_obj_, b.dual_obj_, rtol=1e-5)
    assert np.allclose(a.decision_function(Xte), b.decision_function(Xte), atol=5e-3)


@pytest.mark.parametrize("solver", ["smo", "qp"])
def test_svm_dual_solution_is_feasible(svm_data, solver):
    Xtr, ytr, _, _ = svm_data
    m = SVC(solver=solver, kernel="rbf", C=2.0, gamma=0.02).fit(Xtr, ytr)
    y_pm = np.where(ytr == m.classes_[1], 1.0, -1.0)
    assert m.alpha_.min() >= -1e-9 and m.alpha_.max() <= 2.0 + 1e-9
    assert abs(y_pm @ m.alpha_) < 1e-6


@pytest.mark.parametrize("solver", ["smo", "qp"])
def test_svm_nonlinear_moons(solver):
    X, y = make_moons(200, noise=0.15, random_state=0)
    ours = SVC(solver=solver, kernel="rbf", C=5.0, gamma=2.0).fit(X, y)
    ref = SkSVC(kernel="rbf", C=5.0, gamma=2.0).fit(X, y)
    assert (ours.predict(X) == ref.predict(X)).mean() > 0.99
