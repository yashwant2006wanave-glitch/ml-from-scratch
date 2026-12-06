"""Numerical-correctness tests: optimizers and linear models vs scikit-learn / closed forms."""
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.linear_model import Lasso as SkLasso
from sklearn.linear_model import LogisticRegression as SkLogReg
from sklearn.linear_model import Ridge as SkRidge
from sklearn.preprocessing import StandardScaler

from mlscratch.numpy_ml.linear_models import Lasso, LogisticRegression, Ridge
from mlscratch.numpy_ml.multiclass import OneVsRest
from mlscratch.numpy_ml.optimizers import SGD, Adam, newton_method


def quadratic():
    A = np.array([[3.0, 0.5], [0.5, 1.0]])
    b = np.array([1.0, -2.0])
    return A, b, np.linalg.solve(A, b)  # minimiser of 0.5 x'Ax - b'x


@pytest.mark.parametrize("opt", [SGD(lr=0.1), SGD(lr=0.05, momentum=0.9),
                                 SGD(lr=0.05, momentum=0.9, nesterov=True), Adam(lr=0.05)])
def test_first_order_optimizers_minimise_quadratic(opt):
    A, b, x_star = quadratic()
    x = np.zeros(2)
    for _ in range(3000):
        x = opt.step(x, A @ x - b)
    assert np.allclose(x, x_star, atol=1e-3)


def test_newton_solves_quadratic_in_one_step():
    A, b, x_star = quadratic()
    x, n_iter = newton_method(lambda x: A @ x - b, lambda x: A, np.zeros(2))
    assert np.allclose(x, x_star, atol=1e-9) and n_iter <= 2


@pytest.fixture(scope="module")
def reg_data():
    X, y = load_diabetes(return_X_y=True)
    return StandardScaler().fit_transform(X), y


@pytest.fixture(scope="module")
def clf_data():
    X, y = load_breast_cancer(return_X_y=True)
    return StandardScaler().fit_transform(X), y


@pytest.mark.parametrize("alpha", [0.1, 1.0, 50.0])
def test_ridge_closed_form_matches_sklearn(reg_data, alpha):
    X, y = reg_data
    ours, ref = Ridge(alpha=alpha).fit(X, y), SkRidge(alpha=alpha).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_, atol=1e-8)
    assert np.isclose(ours.intercept_, ref.intercept_)
    assert np.allclose(ours.predict(X), ref.predict(X))


# The diabetes features are strongly collinear and the optimal coefficients are large (~30),
# so Adam needs a larger step size than usual to converge within 3000 iterations.
@pytest.mark.parametrize("solver,lr", [("sgd", 0.05), ("adam", 0.5)])
def test_ridge_gradient_solvers_match_sklearn(reg_data, solver, lr):
    X, y = reg_data
    ours = Ridge(alpha=1.0, solver=solver, lr=lr, n_iter=3000).fit(X, y)
    ref = SkRidge(alpha=1.0).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_, atol=1e-3)


@pytest.mark.parametrize("alpha", [0.01, 0.1, 1.0])
def test_lasso_matches_sklearn(reg_data, alpha):
    X, y = reg_data
    ours = Lasso(alpha=alpha).fit(X, y)
    ref = SkLasso(alpha=alpha, tol=1e-12, max_iter=100000).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_, atol=1e-6)
    assert np.isclose(ours.intercept_, ref.intercept_)
    assert np.array_equal(ours.coef_ == 0, ref.coef_ == 0)  # same sparsity pattern


@pytest.mark.parametrize("C", [0.1, 1.0, 10.0])
def test_logreg_newton_matches_sklearn(clf_data, C):
    X, y = clf_data
    ours = LogisticRegression(C=C, solver="newton").fit(X, y)
    ref = SkLogReg(C=C, tol=1e-12, max_iter=10000).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_[0], atol=1e-4)
    assert np.isclose(ours.intercept_, ref.intercept_[0], atol=1e-4)
    assert np.allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-5)


@pytest.mark.parametrize("solver,lr,n_iter", [("adam", 0.05, 3000), ("sgd", 0.1, 3000)])
def test_logreg_first_order_solvers_match_sklearn(clf_data, solver, lr, n_iter):
    X, y = clf_data
    ours = LogisticRegression(C=1.0, solver=solver, lr=lr, n_iter=n_iter).fit(X, y)
    ref = SkLogReg(C=1.0, tol=1e-12, max_iter=10000).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_[0], atol=2e-2)
    assert (ours.predict(X) == ref.predict(X)).mean() > 0.99


def test_logreg_minibatch_adam_reaches_good_accuracy(clf_data):
    X, y = clf_data
    m = LogisticRegression(solver="adam", lr=0.01, n_iter=100, batch_size=64).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.97


def test_one_vs_rest_logreg_on_iris():
    X, y = load_iris(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    model = OneVsRest(LogisticRegression(C=10.0)).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.9
