"""Gaussian process written from scratch with numpy/scipy (Rasmussen & Williams, Alg. 2.1).

    k(u, u') = s2 * (1 + sqrt(5) r + 5/3 r^2) * exp(-sqrt(5) r),   r^2 = sum_d (u_d - u'_d)^2 / l_d^2
    K        = k(U, U) + (noise + jitter) * I

Inputs U are scaled to [0, 1]^d; y is normalized before fitting. The hyperparameters
theta = log(s2, l_1..l_d, noise) maximize the log marginal likelihood (L-BFGS-B, restarts).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

JITTER = 1e-10   # keeps the Cholesky from failing (= scikit-learn's default alpha)


def matern52(A, B, s2, ls):
    """Matern 5/2 with one length scale per input (ARD)."""
    r = cdist(np.atleast_2d(A) / ls, np.atleast_2d(B) / ls)
    return s2 * (1 + np.sqrt(5) * r + 5 / 3 * r**2) * np.exp(-np.sqrt(5) * r)


class GP:
    def __init__(self, theta=None, optimize=True, n_restarts=10, seed=0, noise_floor=0.0):
        """noise_floor: minimum noise std in y units (0.01 in log(lambda) = ~1 % mesh scatter)."""
        self.theta = None if theta is None else np.asarray(theta, float)
        self.optimize, self.n_restarts, self.seed, self.noise_floor = optimize, n_restarts, seed, noise_floor

    def _bounds(self, d):
        return np.log([(1e-3, 1e3), *[(1e-2, 1e1)] * d, (1e-10, 1e-2)])

    def _K(self, theta):
        s2, ls, noise = np.exp(theta[0]), np.exp(theta[1:-1]), np.exp(theta[-1])
        return matern52(self.U, self.U, s2, ls) + (noise + JITTER) * np.eye(len(self.U))

    def _nll(self, theta):
        try:
            L = cho_factor(self._K(theta), lower=True)
        except np.linalg.LinAlgError:
            return 1e25                              # not positive definite: reject this theta
        a = cho_solve(L, self.yn)
        return 0.5 * self.yn @ a + np.log(np.diag(L[0])).sum() + 0.5 * len(self.yn) * np.log(2 * np.pi)

    def log_marginal_likelihood(self):
        return -self._nll(self.theta)

    def fit(self, U, y):
        self.U, y = np.atleast_2d(U), np.asarray(y, float)
        d = self.U.shape[1]
        self.ym, self.ys = y.mean(), (y.std() or 1.0)
        self.yn = (y - self.ym) / self.ys
        if self.theta is None:
            self.theta = np.log([1.0, *[0.3] * d, 1e-6])
        if self.optimize:
            b = self._bounds(d)                      # noise floor, in normalized-y units
            if self.noise_floor:
                b[-1, 0] = max(b[-1, 0], 2 * np.log(self.noise_floor / self.ys))
                b[-1, 1] = max(b[-1, 1], b[-1, 0])
            rng = np.random.default_rng(self.seed)
            starts = [np.clip(self.theta, b[:, 0], b[:, 1]), *rng.uniform(b[:, 0], b[:, 1], (self.n_restarts, d + 2))]
            runs = [minimize(self._nll, t0, method="L-BFGS-B", bounds=b, options={"ftol": 1e-12, "gtol": 1e-8})
                    for t0 in starts]
            self.theta = min(runs, key=lambda r: r.fun).x   # ponytail: finite-difference gradients, fine up to ~6 inputs
        self.L = cho_factor(self._K(self.theta), lower=True)
        self.alpha = cho_solve(self.L, self.yn)
        return self

    def predict(self, U):
        """Posterior mean and std at U (std includes the noise term)."""
        s2, ls, noise = np.exp(self.theta[0]), np.exp(self.theta[1:-1]), np.exp(self.theta[-1])
        Ks = matern52(U, self.U, s2, ls)
        v = solve_triangular(self.L[0], Ks.T, lower=True)
        var = np.clip(s2 + noise - (v**2).sum(0), 0, None)
        return Ks @ self.alpha * self.ys + self.ym, np.sqrt(var) * self.ys

    def loo(self, U, y):
        """Leave-one-out mean and std in closed form (R&W eq. 5.12), no refitting."""
        self.fit(U, y)
        d = np.diag(cho_solve(self.L, np.eye(len(self.yn))))    # diag of K^-1
        return (self.yn - self.alpha / d) * self.ys + self.ym, np.sqrt(1 / d) * self.ys
