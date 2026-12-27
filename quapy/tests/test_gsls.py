import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

import quapy as qp
from quapy.functional import check_prevalence_vector
from quapy.method.confidence import (
    GSLS, ConfidenceIntervals, _gsls_remain_exact, _gsls_remain_slsqp, _gsls_complement_weight, _gsls_count_pmf
)
from quapy.tests._synthetic import make_dataset


def _objective(remain, calib_hist, target_hist):
    """a+b = (1-w_loss) + (1-w_gain), the quantity maximized by the GSLS fit"""
    return 2 - _gsls_complement_weight(calib_hist, remain) - _gsls_complement_weight(target_hist, remain)


def _random_hists(rng):
    B = int(rng.integers(3, 25))
    C = rng.dirichlet(np.ones(B) * rng.uniform(0.2, 3))
    T = 0.7 * rng.dirichlet(C * 50 + 1e-3) + 0.3 * rng.dirichlet(np.ones(B))
    if rng.random() < 0.3:
        T[rng.integers(B)] = 0
        T /= T.sum()
    return C, T


class TestGSLSSolver(unittest.TestCase):

    def test_exact_solver_is_optimal(self):
        # the exact solution is a valid histogram, and no t on a dense grid improves on it
        rng = np.random.default_rng(0)
        ts = np.linspace(1e-4, 1 - 1e-4, 2001)
        for _ in range(200):
            C, T = _random_hists(rng)
            R = _gsls_remain_exact(C, T)
            self.assertTrue(np.all(R >= 0))
            self.assertAlmostEqual(R.sum(), 1.)
            S = (C > 0) & (T > 0)
            grid_best = max(1., np.minimum(C[S][None] / ts[:, None], T[S][None] / (1 - ts[:, None])).sum(1).max())
            self.assertGreaterEqual(_objective(R, C, T) + 1e-9, grid_best)

    def test_exact_not_worse_than_slsqp(self):
        rng = np.random.default_rng(1)
        for _ in range(5):
            C, T = _random_hists(rng)
            exact = _objective(_gsls_remain_exact(C, T), C, T)
            slsqp = _objective(_gsls_remain_slsqp(C, T, random_state=0), C, T)
            self.assertGreaterEqual(exact + 1e-9, slsqp)

    def test_no_shift_means_no_gain_no_loss(self):
        C = np.array([0.1, 0.2, 0.3, 0.4])
        R = _gsls_remain_exact(C, C.copy())
        np.testing.assert_allclose(R, C)
        self.assertAlmostEqual(_gsls_complement_weight(C, R), 0.)

    def test_disjoint_histograms(self):
        C, T = np.array([0.5, 0.5, 0., 0.]), np.array([0., 0., 0.5, 0.5])
        R = _gsls_remain_exact(C, T)
        self.assertAlmostEqual(_objective(R, C, T), 1.)

    def test_count_pmf(self):
        rng = np.random.default_rng(2)
        posteriors = rng.uniform(0.3, 0.7, size=200)
        for loss, gain in [(0., 0.), (0.2, 0.), (0., 0.3), (0.4, 0.25), (1., 0.)]:
            pmf = _gsls_count_pmf(posteriors, loss, gain)
            self.assertEqual(pmf.shape, (201,))
            self.assertTrue(np.all(pmf >= -1e-12))
            self.assertAlmostEqual(pmf.sum(), 1.)
        # without gain and loss, the expected count is the PCC estimate
        pmf = _gsls_count_pmf(posteriors, 0., 0.)
        self.assertAlmostEqual(np.sum(pmf * np.arange(201)), posteriors.sum(), places=6)


class TestGSLSQuantifier(unittest.TestCase):

    def _fit(self, n_classes, **kwargs):
        data = make_dataset(n_train=300, n_test=100, n_classes=n_classes, n_features=10, random_state=n_classes)
        return GSLS(LogisticRegression(max_iter=2000), **kwargs).fit(*data.training.Xy), data

    def test_binary(self):
        model, data = self._fit(2)
        estim, region = model.predict_conf(data.test.X)
        self.assertTrue(check_prevalence_vector(estim))
        self.assertIsInstance(region, ConfidenceIntervals)
        # the negative class mirrors the positive one
        self.assertAlmostEqual(region.I_low[0], 1 - region.I_high[1])
        self.assertAlmostEqual(region.I_high[0], 1 - region.I_low[1])
        self.assertTrue(np.all(region.I_low <= estim) and np.all(estim <= region.I_high))
        self.assertIn(region.coverage(data.test.prevalence()), (0., 1.))

    def test_multiclass(self):
        for solver in GSLS.SOLVERS:
            model, data = self._fit(3, solver=solver, val_split=0.4)
            estim, region = model.predict_conf(data.test.X, confidence_level=0.9)
            self.assertTrue(check_prevalence_vector(estim))
            self.assertTrue(np.all(region.I_low <= region.I_high))
            self.assertEqual(region.confidence_level, 0.9)
            np.testing.assert_allclose(model.predict(data.test.X), estim)

    def test_from_bounds(self):
        region = ConfidenceIntervals.from_bounds([0.3, 0.7], [0.2, 0.6], [0.4, 0.8], confidence_level=0.9)
        self.assertEqual(region.coverage(np.array([0.3, 0.7])), 1.)
        self.assertEqual(region.coverage(np.array([0.5, 0.5])), 0.)
        self.assertIsNone(region.samples)
        np.testing.assert_allclose(region.point_estimate(), [0.3, 0.7])


if __name__ == '__main__':
    unittest.main()
