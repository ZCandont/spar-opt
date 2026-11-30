"""GP checks: matches scikit-learn, fits as well as scikit-learn, closed-form LOO is exact."""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from sparopt.gp import GP

rng = np.random.default_rng(0)
U = rng.random((15, 3))
y = np.sin(3 * U[:, 0]) + U[:, 1] ** 2 - 0.5 * U[:, 2]


def sklearn_gp():
    k = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern([0.3] * 3, (1e-2, 1e1), nu=2.5)
         + WhiteKernel(1e-6, (1e-10, 1e-2)))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=10, random_state=0).fit(U, y)


def test_predictions_match_sklearn_with_same_hyperparameters():
    ref = sklearn_gp()
    k = ref.kernel_
    theta = np.log([k.k1.k1.constant_value, *k.k1.k2.length_scale, k.k2.noise_level])
    Ut = rng.random((50, 3))
    mu, sd = GP(theta, optimize=False).fit(U, y).predict(Ut)
    mu_r, sd_r = ref.predict(Ut, return_std=True)
    np.testing.assert_allclose(mu, mu_r, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(sd, sd_r, rtol=1e-3, atol=1e-6)


def test_fit_reaches_sklearn_likelihood():
    assert GP().fit(U, y).log_marginal_likelihood() >= sklearn_gp().log_marginal_likelihood_value_ - 1e-3


def test_closed_form_loo_matches_brute_force():
    gp = GP(optimize=False)
    mu, sd = gp.loo(U, y)
    K = gp._K(gp.theta)
    for i in range(len(y)):
        k = np.delete(np.arange(len(y)), i)
        w = np.linalg.solve(K[np.ix_(k, k)], K[k, i])
        assert np.isclose(mu[i], (w @ gp.yn[k]) * gp.ys + gp.ym)
        assert np.isclose(sd[i], np.sqrt(K[i, i] - w @ K[k, i]) * gp.ys)
