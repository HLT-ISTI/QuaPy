from numbers import Number
from typing import Iterable

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.metrics import confusion_matrix

import quapy as qp
import quapy.functional as F
from quapy.functional import CompositionalTransformation, CLRtransformation, ILRtransformation
from quapy.data import LabelledCollection
from quapy.method.aggregative import AggregativeQuantifier, AggregativeCrispQuantifier, AggregativeSoftQuantifier, BinaryAggregativeQuantifier
from scipy.stats import chi2, norm
from sklearn.utils import resample
from abc import ABC, abstractmethod
from scipy.special import factorial
import copy
from tqdm import tqdm

"""
This module provides implementation of different types of confidence regions, and the implementation of Bootstrap
for AggregativeQuantifiers.
"""


def _get_bayesian_module():
    from quapy.method import _bayesian
    return _bayesian

class ConfidenceRegionABC(ABC):
    """
    Abstract class of confidence regions
    """

    @abstractmethod
    def point_estimate(self) -> np.ndarray:
        """
        Returns the point estimate corresponding to a set of bootstrap estimates.

        :return: np.ndarray
        """
        ...

    def ndim(self) -> int:
        """
        Number of dimensions of the region. This number corresponds to the total number of classes. The dimensionality
        of the simplex is therefore ndim-1

        :return: int
        """
        return len(self.point_estimate())

    @abstractmethod
    def coverage(self, true_value) -> float:
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """
        ...

    def simplex_portion(self):
        """
        Computes the fraction of the simplex which is covered by the region. This is not the volume of the region
        itself (which could lie outside the boundaries of the simplex), but the actual fraction of the simplex
        contained in the region. A default implementation, based on Monte Carlo approximation, is provided.

        :return: float, the fraction of the simplex covered by the region
        """
        if not hasattr(self, '_simplex_portion_cache'):
            self._simplex_portion_cache = self.montecarlo_proportion()
        return self._simplex_portion_cache

    def montecarlo_proportion(self, n_trials=10_000):
        """
        Estimates, via a Monte Carlo approach, the fraction of the simplex covered by the region. This is carried
        out by returning the fraction of the `n_trials` points, uniformly drawn at random from the simplex, that
        are included in the region. The value is only computed once when multiple calls are made.

        :return: float in [0,1]
        """
        if not hasattr(self, '_montecarlo_proportion_cache'):
            self._montecarlo_proportion_cache = {}
        if n_trials not in self._montecarlo_proportion_cache:
            with qp.util.temp_seed(0):
                uniform_simplex = F.uniform_simplex_sampling(n_classes=self.ndim(), size=n_trials)
            self._montecarlo_proportion_cache[n_trials] = np.clip(self.coverage(uniform_simplex), 0., 1.)
        return self._montecarlo_proportion_cache[n_trials]

    @property
    @abstractmethod
    def samples(self):
        """ Returns internal samples """
        ...

    def __contains__(self, p):
        """
        Overloads in operator, checks if `p` is contained in the region

        :param p: array-like
        :return: boolean
        """
        p = np.asarray(p)
        assert p.ndim==1, f'unexpected shape for point parameter'
        return self.coverage(p)==1.

    def closest_point_in_region(self, p, tol=1e-6, max_iter=30):
        """
        Finds the closes point to p that belongs to the region. Assumes the region is convex.

        :param p: array-like, the point
        :param tol: float, error tolerance
        :param max_iter: int, max number of iterations
        :returns: array-like, the closes point to p in the segment between p and the center of the region, that
            belongs to the region
        """
        p = np.asarray(p, dtype=float)

        # if p in region, returns p itself
        if p in self:
            return p.copy()

        # center of the region
        c = self.point_estimate()

        # binary search in [0,1], interpolation parameter
        # low=closest to p, high=closest to c
        low, high = 0.0, 1.0
        for _ in range(max_iter):
            mid = 0.5 * (low + high)
            x = p*(1-mid) + c*mid
            if x in self:
                high = mid
            else:
                low = mid
            if high - low < tol:
                break

        in_boundary = p*(1-high) + c*high
        return in_boundary


class WithConfidenceABC(ABC):
    """
    Abstract class for confidence regions.
    """
    REGION_TYPE = ['intervals', 'ellipse', 'ellipse-clr', 'ellipse-ilr']

    @abstractmethod
    def predict_conf(self, instances, confidence_level=0.95) -> (np.ndarray, ConfidenceRegionABC):
        """
        Adds the method `predict_conf` to the interface. This method returns not only the point-estimate, but
        also the confidence region around it.

        :param instances: a np.ndarray of shape (n_instances, n_features,)
        :param confidence_level: float in (0, 1), default is 0.95
        :return: a tuple (`point_estimate`, `conf_region`), where `point_estimate` is a np.ndarray of shape
            (n_classes,) and  `conf_region` is an object from :class:`ConfidenceRegionABC`
        """
        ...

    def quantify_conf(self, instances, confidence_level=0.95) -> (np.ndarray, ConfidenceRegionABC):
        """
        Alias to `predict_conf`. This method returns not only the point-estimate, but
        also the confidence region around it.

        :param instances: a np.ndarray of shape (n_instances, n_features,)
        :param confidence_level: float in (0, 1), default is 0.95
        :return: a tuple (`point_estimate`, `conf_region`), where `point_estimate` is a np.ndarray of shape
            (n_classes,) and  `conf_region` is an object from :class:`ConfidenceRegionABC`
        """
        return self.predict_conf(instances=instances, confidence_level=confidence_level)

    @classmethod
    def construct_region(cls, prev_estims, confidence_level=0.95, method='intervals', bonferroni=False)->ConfidenceRegionABC:
        """
        Construct a confidence region given many prevalence estimations.

        :param prev_estims: np.ndarray of shape (n_estims, n_classes)
        :param confidence_level: float, the confidence level for the region (default 0.95)
        :param method: str, indicates the method for constructing regions. Set to `intervals` for
            constructing confidence intervals (default), or to `ellipse` for constructing an
            ellipse in the probability simplex, or to `ellipse-clr` for constructing an ellipse
            in the Centered-Log Ratio (CLR) unconstrained space.
        :param bonferroni: bool (default False), whether to apply Bonferroni correction when
            `method='intervals'`. This parameter has no effect for ellipse-based regions.
        """
        region = None
        if method == 'intervals':
            region = ConfidenceIntervals(
                prev_estims,
                confidence_level=confidence_level,
                bonferroni_correction=bonferroni,
            )
        elif method == 'ellipse':
            region = ConfidenceEllipseSimplex(prev_estims, confidence_level=confidence_level)
        elif method == 'ellipse-clr':
            region = ConfidenceEllipseCLR(prev_estims, confidence_level=confidence_level)
        elif method == 'ellipse-ilr':
            region = ConfidenceEllipseILR(prev_estims, confidence_level=confidence_level)

        if region is None:
            raise NotImplementedError(f'unknown method {method}')

        return region

def simplex_volume(n):
    """
    Computes the volume of the n-dimensional simplex. For n classes, the corresponding volume
    is :meth:`simplex_volume(n-1)` since the simplex has one degree of freedom less.

    :param n: int, the dimensionality of the simplex
    :return: float, the volume of the n-dimensional simplex
    """
    return 1 / factorial(n)


def within_ellipse_prop__(values, mean, prec_matrix, chi2_critical):
    """
    Checks the proportion of values that belong to the ellipse with center `mean` and precision matrix `prec_matrix`
    at a distance `chi2_critical`.

    :param values: a np.ndarray of shape (n_dim,) or (n_values, n_dim,)
    :param mean: a np.ndarray of shape (n_dim,) with the center of the ellipse
    :param prec_matrix: a np.ndarray with the precision matrix (inverse of the
        covariance matrix) of the ellipse. If this inverse cannot be computed
        then None must be passed
    :param chi2_critical: float, the chi2 critical value

    :return: float in [0,1], the fraction of values that are contained in the ellipse
        defined by the mean (center), the precision matrix (shape), and the chi2_critical value (distance).
        If `values` is only one value, then either 0. (not contained) or 1. (contained) is returned.
    """
    if prec_matrix is None:
        return 0.

    diff = values - mean  # Mahalanobis distance

    d_M_squared = diff @ prec_matrix @ diff.T  # d_M^2
    if d_M_squared.ndim == 2:
        d_M_squared = np.diag(d_M_squared)

    within_elipse = (d_M_squared <= chi2_critical)

    if isinstance(within_elipse, np.ndarray):
        within_elipse = np.mean(within_elipse)

    return within_elipse * 1.0


def within_ellipse_prop(values, mean, prec_matrix, chi2_critical):
    """
        Checks the proportion of values that belong to the ellipse with center `mean` and precision matrix `prec_matrix`
        at a distance `chi2_critical`.

        :param values: a np.ndarray of shape (n_dim,) or (n_values, n_dim,)
        :param mean: a np.ndarray of shape (n_dim,) with the center of the ellipse
        :param prec_matrix: a np.ndarray with the precision matrix (inverse of the
            covariance matrix) of the ellipse. If this inverse cannot be computed
            then None must be passed
        :param chi2_critical: float, the chi2 critical value

        :return: float in [0,1], the fraction of values that are contained in the ellipse
            defined by the mean (center), the precision matrix (shape), and the chi2_critical value (distance).
            If `values` is only one value, then either 0. (not contained) or 1. (contained) is returned.
        """
    if prec_matrix is None:
        return 0.

    values = np.atleast_2d(values)
    diff = values - mean
    d_M_squared = np.sum(diff @ prec_matrix * diff, axis=-1)
    within_ellipse = d_M_squared <= chi2_critical

    if len(within_ellipse) == 1:
        return float(within_ellipse[0])
    else:
        return float(np.mean(within_ellipse))


def closest_point_on_ellipsoid(p, mean, cov, chi2_critical, tol=1e-9, max_iter=100):
    """
    Computes the closest point on the ellipsoid defined by:
        (x - mean)^T cov^{-1} (x - mean) = chi2_critical
    """

    p = np.asarray(p)
    mean = np.asarray(mean)
    Sigma = np.asarray(cov)

    # Precompute precision matrix
    P = np.linalg.pinv(Sigma)
    d = P.shape[0]

    # Define v = p - mean
    v = p - mean

    # If p is inside the ellipsoid, return p itself
    M_dist = v @ P @ v
    if M_dist <= chi2_critical:
        return p.copy()

    # Function to compute x(lambda)
    def x_lambda(lmbda):
        A = np.eye(d) + lmbda * P
        return mean + np.linalg.solve(A, v)

    # Function whose root we want: f(lambda) = Mahalanobis distance - chi2
    def f(lmbda):
        x = x_lambda(lmbda)
        diff = x - mean
        return diff @ P @ diff - chi2_critical

    # Bisection search over lambda >= 0
    l_low, l_high = 0.0, 1.0

    # Increase high until f(high) < 0
    while f(l_high) > 0:
        l_high *= 2
        if l_high > 1e12:
            raise RuntimeError("Failed to bracket the root.")

    # Bisection
    for _ in range(max_iter):
        l_mid = 0.5 * (l_low + l_high)
        fm = f(l_mid)
        if abs(fm) < tol:
            break
        if fm > 0:
            l_low = l_mid
        else:
            l_high = l_mid

    l_opt = l_mid
    return x_lambda(l_opt)


class ConfidenceIntervals(ConfidenceRegionABC):
    """
    Instantiates a region based on (independent) Confidence Intervals.

    :param samples: np.ndarray of shape (n_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    :param bonferroni_correction: bool (default False), if True, a Bonferroni correction
        is applied to the significance level (`alpha`) before computing confidence intervals.
        The correction consists of replacing `alpha` with `alpha/n_classes`. When
        `n_classes=2` the correction is not applied because there is only one verification test
        since the other class is constrained. This is not necessarily true for n_classes>2.
    """
    def __init__(self, samples, confidence_level=0.95, bonferroni_correction=False):
        assert 0 < confidence_level < 1, f'{confidence_level=} must be in range(0,1)'
        assert samples.ndim == 2, 'unexpected shape; must be (n_bootstrap_samples, n_classes)'

        samples = np.asarray(samples)

        self.means_ = samples.mean(axis=0)
        self.confidence_level = confidence_level
        alpha = 1-confidence_level
        if bonferroni_correction:
            n_classes = samples.shape[-1]
            if n_classes>2:
                alpha = alpha/n_classes
        low_perc = (alpha/2.)*100
        high_perc = (1-alpha/2.)*100
        self.I_low, self.I_high = np.percentile(samples, q=[low_perc, high_perc], axis=0)
        self._samples = samples
        self.alpha = alpha

    @classmethod
    def from_bounds(cls, point_estimate, I_low, I_high, confidence_level=0.95):
        """
        Instantiates the intervals from explicit class-wise bounds, for methods that derive the intervals
        analytically rather than from samples (e.g., :class:`GSLS`). The resulting object has no samples.

        :param point_estimate: np.ndarray of shape (n_classes,)
        :param I_low: np.ndarray of shape (n_classes,), lower bounds
        :param I_high: np.ndarray of shape (n_classes,), upper bounds
        :param confidence_level: float, the confidence level the bounds correspond to (default 0.95)
        :return: an instance of :class:`ConfidenceIntervals`
        """
        assert 0 < confidence_level < 1, f'{confidence_level=} must be in range(0,1)'
        I_low, I_high = np.asarray(I_low, dtype=float), np.asarray(I_high, dtype=float)
        assert I_low.shape == I_high.shape == np.shape(point_estimate), 'unexpected shapes'
        assert np.all(I_low <= I_high), 'lower bounds must not exceed upper bounds'
        region = cls.__new__(cls)
        region.means_ = np.asarray(point_estimate, dtype=float)
        region.confidence_level = confidence_level
        region.alpha = 1 - confidence_level
        region.I_low, region.I_high = I_low, I_high
        region._samples = None
        return region

    @property
    def samples(self):
        return self._samples

    def point_estimate(self):
        """
        Returns the point estimate, the class-wise average of the bootstrapped estimates

        :return: np.ndarray of shape (n_classes,)
        """
        return self.means_

    def coverage(self, true_value):
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """
        within_intervals = np.logical_and(self.I_low <= true_value, true_value <= self.I_high)
        within_all_intervals = np.all(within_intervals, axis=-1, keepdims=True)
        proportion = within_all_intervals.mean()

        return proportion

    def coverage_soft(self, true_value):
        within_intervals = np.logical_and(self.I_low <= true_value, true_value <= self.I_high)
        return np.mean(within_intervals.astype(float))

    def __repr__(self):
        return '['+', '.join(f'({low:.4f}, {high:.4f})' for (low,high) in zip(self.I_low, self.I_high))+']'

    @property
    def n_dim(self):
        return len(self.I_low)

    def winkler_scores(self, true_prev, alpha=None, add_ae=False):
        true_prev = np.asarray(true_prev)
        assert true_prev.ndim == 1, 'unexpected dimensionality for true_prev'
        assert len(true_prev)==self.n_dim, \
            f'unexpected number of dimensions; found {true_prev.ndim}, expected {self.n_dim}'

        def winkler_score(low, high, true_val, alpha, center):
            amp = high-low
            scale_cost = 2./alpha
            cost = np.max([0, low-true_val], axis=0) + np.max([0, true_val-high], axis=0)
            err = 0
            if add_ae:
                err = abs(true_val - center)
            return amp + scale_cost*cost + err

        alpha = alpha or self.alpha
        return np.asarray(
            [winkler_score(low_i, high_i, true_v, alpha, center)
                for (low_i, high_i, true_v, center) in zip(self.I_low, self.I_high, true_prev, self.point_estimate())]
        )

    def mean_winkler_score(self, true_prev, alpha=None, add_ae=False):
        return np.mean(self.winkler_scores(true_prev, alpha=alpha, add_ae=add_ae))



class ConfidenceEllipseSimplex(ConfidenceRegionABC):
    """
    Instantiates a Confidence Ellipse in the probability simplex.

    :param samples: np.ndarray of shape (n_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    """

    def __init__(self, samples, confidence_level=0.95):

        assert 0. < confidence_level < 1., f'{confidence_level=} must be in range(0,1)'

        samples = np.asarray(samples)

        self.confidence_level = confidence_level
        self.mean_ = samples.mean(axis=0)
        self.cov_ = np.cov(samples, rowvar=False, ddof=1)

        try:
            self.precision_matrix_ = np.linalg.pinv(self.cov_)
        except np.linalg.LinAlgError:
            self.precision_matrix_ = None

        self.dim = samples.shape[-1]
        self.ddof = self.dim - 1

        # critical chi-square value
        self.confidence_level = confidence_level
        self.chi2_critical_ = chi2.ppf(confidence_level, df=self.ddof)
        self._samples = samples
        self.alpha = 1.-confidence_level

    @property
    def samples(self):
        return self._samples

    def point_estimate(self):
        """
        Returns the point estimate, the center of the ellipse.

        :return: np.ndarray of shape (n_classes,)
        """
        return self.mean_

    def coverage(self, true_value):
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """
        return within_ellipse_prop(true_value, self.mean_, self.precision_matrix_, self.chi2_critical_)

    def closest_point_in_region(self, p, tol=1e-6, max_iter=30):
        return closest_point_on_ellipsoid(
            p,
            mean=self.mean_,
            cov=self.cov_,
            chi2_critical=self.chi2_critical_
        )


class ConfidenceEllipseTransformed(ConfidenceRegionABC):
    """
    Instantiates a Confidence Ellipse in a transformed space.

    :param samples: np.ndarray of shape (n_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    """

    def __init__(self, samples, transformation: CompositionalTransformation, confidence_level=0.95):
        samples = np.asarray(samples)
        self.transformation = transformation
        self.confidence_level = confidence_level
        Z = self.transformation(samples)
        self.mean_ = np.mean(samples, axis=0)
        # self.mean_ = self.transformation.inverse(np.mean(Z, axis=0))
        self.conf_region_z = ConfidenceEllipseSimplex(Z, confidence_level=confidence_level)
        self._samples = samples
        self.alpha = 1.-confidence_level

    @property
    def samples(self):
        return self._samples

    def point_estimate(self):
        """
        Returns the point estimate, the center of the ellipse.

        :return: np.ndarray of shape (n_classes,)
        """
        # The inverse of the CLR does not coincide with the true mean, because the geometric mean
        # requires smoothing the prevalence vectors and this affects the softmax (inverse);
        # return self.clr.inverse(self.mean_) # <- does not coincide
        return self.mean_

    def coverage(self, true_value):
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """
        transformed_values = self.transformation(true_value)
        return self.conf_region_z.coverage(transformed_values)

    def closest_point_in_region(self, p, tol=1e-6, max_iter=30):
        p_prime = self.transformation(p)
        b_prime = self.conf_region_z.closest_point_in_region(p_prime, tol=tol, max_iter=max_iter)
        b = self.transformation.inverse(b_prime)
        return b


class ConfidenceEllipseCLR(ConfidenceEllipseTransformed):
    """
    Instantiates a Confidence Ellipse in the Centered-Log Ratio (CLR) space.

    :param samples: np.ndarray of shape (n_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    """
    def __init__(self, samples, confidence_level=0.95):
        super().__init__(samples, CLRtransformation(), confidence_level=confidence_level)


class ConfidenceEllipseILR(ConfidenceEllipseTransformed):
    """
    Instantiates a Confidence Ellipse in the Isometric-Log Ratio (CLR) space.

    :param samples: np.ndarray of shape (n_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    """
    def __init__(self, samples, confidence_level=0.95):
        super().__init__(samples, ILRtransformation(), confidence_level=confidence_level)



class ConfidenceIntervalsTransformed(ConfidenceRegionABC):
    """
    Instantiates a Confidence Interval region in a transformed space.

    :param samples: np.ndarray of shape (n_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    :param bonferroni_correction: bool (default False), if True, a Bonferroni correction
        is applied to the significance level (`alpha`) before computing confidence intervals.
        The correction consists of replacing `alpha` with `alpha/n_classes`. When
        `n_classes=2` the correction is not applied because there is only one verification test
        since the other class is constrained. This is not necessarily true for n_classes>2.
    """

    def __init__(self, samples, transformation: CompositionalTransformation, confidence_level=0.95, bonferroni_correction=False):
        samples = np.asarray(samples)
        self.transformation = transformation
        self.confidence_level = confidence_level
        Z = self.transformation(samples)
        self.mean_ = np.mean(samples, axis=0)
        # self.mean_ = self.transformation.inverse(np.mean(Z, axis=0))
        self.conf_region_z = ConfidenceIntervals(Z, confidence_level=confidence_level, bonferroni_correction=bonferroni_correction)
        self._samples = samples
        self.alpha = 1.-confidence_level

    @property
    def samples(self):
        return self._samples

    def point_estimate(self):
        """
        Returns the point estimate, the center of the ellipse.

        :return: np.ndarray of shape (n_classes,)
        """
        # The inverse of the CLR does not coincide with the true mean, because the geometric mean
        # requires smoothing the prevalence vectors and this affects the softmax (inverse);
        # return self.clr.inverse(self.mean_) # <- does not coincide
        return self.mean_

    def coverage(self, true_value):
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """
        transformed_values = self.transformation(true_value)
        return self.conf_region_z.coverage(transformed_values)

    def coverage_soft(self, true_value):
        transformed_values = self.transformation(true_value)
        return self.conf_region_z.coverage_soft(transformed_values)

    def winkler_scores(self, true_prev, alpha=None, add_ae=False):
        transformed_values = self.transformation(true_prev)
        return self.conf_region_z.winkler_scores(transformed_values, alpha=alpha, add_ae=add_ae)

    def mean_winkler_score(self, true_prev, alpha=None, add_ae=False):
        transformed_values = self.transformation(true_prev)
        return self.conf_region_z.mean_winkler_score(transformed_values, alpha=alpha, add_ae=add_ae)


class ConfidenceIntervalsCLR(ConfidenceIntervalsTransformed):
    """
    Instantiates a Confidence Intervals in the Centered-Log Ratio (CLR) space.

    :param samples: np.ndarray of shape (n_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    :param bonferroni_correction: bool (default False), if True, a Bonferroni correction
        is applied to the significance level (`alpha`) before computing confidence intervals.
        The correction consists of replacing `alpha` with `alpha/n_classes`. When
        `n_classes=2` the correction is not applied because there is only one verification test
        since the other class is constrained. This is not necessarily true for n_classes>2.
    """
    def __init__(self, samples, confidence_level=0.95, bonferroni_correction=False):
        super().__init__(samples, CLRtransformation(), confidence_level=confidence_level, bonferroni_correction=bonferroni_correction)


class ConfidenceIntervalsILR(ConfidenceIntervalsTransformed):
    """
    Instantiates a Confidence Intervals in the Isometric-Log Ratio (CLR) space.

    :param samples: np.ndarray of shape (n_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    :param bonferroni_correction: bool (default False), if True, a Bonferroni correction
        is applied to the significance level (`alpha`) before computing confidence intervals.
        The correction consists of replacing `alpha` with `alpha/n_classes`. When
        `n_classes=2` the correction is not applied because there is only one verification test
        since the other class is constrained. This is not necessarily true for n_classes>2.
    """
    def __init__(self, samples, confidence_level=0.95, bonferroni_correction=False):
        super().__init__(samples, ILRtransformation(), confidence_level=confidence_level, bonferroni_correction=bonferroni_correction)



class AggregativeBootstrap(WithConfidenceABC, AggregativeQuantifier):
    """
    Aggregative Bootstrap allows any AggregativeQuantifier to get confidence regions around
    point-estimates of class prevalence values. This method implements some optimizations for
    speeding up the computations, which are only possible due to the two phases of the aggregative
    quantifiers.

    During training, the bootstrap repetitions are only carried out over pre-classified training instances,
    after the classifier has been trained (only once), in order to train a series of aggregation
    functions (model-based approach).

    During inference, the bootstrap repetitions are applied to the pre-classified test instances.

    See
    `Moreo, A., Salvati, N.
    An Efficient Method for Deriving Confidence Intervals in Aggregative Quantification.
    Learning to Quantify: Methods and Applications (LQ 2025), co-located at ECML-PKDD 2025.
    pp 12-33 <https://lq-2025.github.io/proceedings/CompleteVolume.pdf>`_

    :param quantifier: an aggregative quantifier
    :para n_train_samples: int, the number of training resamplings (defaults to 1, set to > 1 to activate a
        model-based bootstrap approach)
    :para n_test_samples: int, the number of test resamplings (defaults to 500, set to > 1 to activate a
        population-based bootstrap approach)
    :param confidence_level: float, the confidence level for the confidence region (default 0.95)
    :param region: string, set to `intervals` for constructing confidence intervals (default), or to
        `ellipse` for constructing an ellipse in the probability simplex, or to `ellipse-clr` for
        constructing an ellipse in the Centered-Log Ratio (CLR) unconstrained space.
    :param bonferroni: bool (default False), whether to apply Bonferroni correction when
        `region='intervals'`. This parameter has no effect for ellipse-based regions.
    :param random_state: int for replicating samples, None (default) for non-replicable samples
    """

    def __init__(self,
                 quantifier: AggregativeQuantifier,
                 n_train_samples=1,
                 n_test_samples=500,
                 confidence_level=0.95,
                 region='intervals',
                 bonferroni=False,
                 random_state=None,
                 verbose=False):

        assert isinstance(quantifier, AggregativeQuantifier), \
            f'base quantifier does not seem to be an instance of {AggregativeQuantifier.__name__}'
        assert n_train_samples >= 1, \
            f'{n_train_samples=} must be >= 1'
        assert n_test_samples >= 1, \
            f'{n_test_samples=} must be >= 1'
        assert n_test_samples>1 or n_train_samples>1, \
            f'either {n_test_samples=} or {n_train_samples=} must be >1'

        self.quantifier = quantifier
        self.n_train_samples = n_train_samples
        self.n_test_samples = n_test_samples
        self.confidence_level = confidence_level
        self.region = region
        self.bonferroni = bonferroni
        self.random_state = random_state
        self.verbose = verbose

    def aggregation_fit(self, classif_predictions, labels):

        self.quantifiers = []
        if self.n_train_samples==1:
            self.quantifier.aggregation_fit(classif_predictions, labels)
            self.quantifiers.append(self.quantifier)
        else:
            if classif_predictions is None or labels is None:
                # The entire dataset was consumed for classifier training, implying there is no need for training
                # an aggregation function. If the bootstrap method was configured to train different aggregators
                # (i.e., self.n_train_samples>1), then an error is raise. Otherwise, the method ends.
                if self.n_train_samples > 1:
                    raise ValueError(
                        f'The underlying quantifier ({self.quantifier.__class__.__name__}) has consumed, all training '
                        f'data, meaning the aggregation function needs none, but {self.n_train_samples=} is > 1, which '
                        f'is inconsistent.'
                    )
            else:
                # model-based bootstrap (only on the aggregative part)
                data = LabelledCollection(classif_predictions, labels, classes=self.classes_)
                n_examples = len(data)
                full_index = np.arange(n_examples)
                with qp.util.temp_seed(self.random_state):
                    for i in range(self.n_train_samples):
                        quantifier = copy.deepcopy(self.quantifier)
                        index = resample(full_index, n_samples=n_examples)
                        classif_predictions_i = classif_predictions.sampling_from_index(index)
                        data_i = data.sampling_from_index(index)
                        quantifier.aggregation_fit(classif_predictions_i, data_i)
                        self.quantifiers.append(quantifier)
        return self

    def aggregate(self, classif_predictions: np.ndarray):
        prev_mean, self.confidence = self.aggregate_conf(classif_predictions)
        return prev_mean

    def aggregate_conf_sequential__(self, classif_predictions: np.ndarray, confidence_level=None):
        if confidence_level is None:
            confidence_level = self.confidence_level

        n_samples = classif_predictions.shape[0]
        prevs = []
        with qp.util.temp_seed(self.random_state):
            for quantifier in self.quantifiers:
                for i in tqdm(range(self.n_test_samples), desc='resampling', total=self.n_test_samples, disable=not self.verbose):
                    sample_i = resample(classif_predictions, n_samples=n_samples)
                    prev_i = quantifier.aggregate(sample_i)
                    prevs.append(prev_i)

        conf = WithConfidenceABC.construct_region(prevs, confidence_level, method=self.region, bonferroni=self.bonferroni)
        prev_estim = conf.point_estimate()

        return prev_estim, conf

    def aggregate_conf(self, classif_predictions: np.ndarray, confidence_level=None):
        confidence_level = confidence_level or self.confidence_level


        n_samples = classif_predictions.shape[0]
        prevs = []
        with qp.util.temp_seed(self.random_state):
            for quantifier in self.quantifiers:
                results = Parallel(n_jobs=-1)(
                    delayed(bootstrap_once)(i, classif_predictions, quantifier, n_samples)
                    for i in range(self.n_test_samples)
                )
                prevs.extend(results)

        prevs = np.array(prevs)
        conf = WithConfidenceABC.construct_region(prevs, confidence_level, method=self.region, bonferroni=self.bonferroni)
        prev_estim = conf.point_estimate()

        return prev_estim, conf

    def fit(self, X, y):
        self.quantifier._check_init_parameters()
        classif_predictions, labels = self.quantifier.classifier_fit_predict(X, y)
        self.aggregation_fit(classif_predictions, labels)
        return self

    def predict_conf(self, instances, confidence_level=None) -> (np.ndarray, ConfidenceRegionABC):
        predictions = self.quantifier.classify(instances)
        return self.aggregate_conf(predictions, confidence_level=confidence_level)

    @property
    def classifier(self):
        return self.quantifier.classifier

    def _classifier_method(self):
        return self.quantifier._classifier_method()


def bootstrap_once(i, classif_predictions, quantifier, n_samples):
    idx = np.random.randint(0, len(classif_predictions), n_samples)
    sample = classif_predictions[idx]
    prev = quantifier.aggregate(sample)
    return prev


class BayesianCC(AggregativeCrispQuantifier, WithConfidenceABC):
    """
    `Bayesian quantification <https://arxiv.org/abs/2302.09159>`_ method (by Albert Ziegler and Paweł Czyż),
    which is a variant of :class:`ACC` that calculates the posterior probability distribution
    over the prevalence vectors, rather than providing a point estimate obtained
    by matrix inversion.

    Can be used to diagnose degeneracy in the predictions visible when the confusion
    matrix has high condition number or to quantify uncertainty around the point estimate.

    This method relies on extra dependencies, which have to be installed via:
    `$ pip install quapy[bayes]`

    :param classifier: a scikit-learn's BaseEstimator, or None, in which case the classifier is taken to be
        the one indicated in `qp.environ['DEFAULT_CLS']`
    :param val_split:  specifies the data used for generating classifier predictions. This specification
        can be made as float in (0, 1) indicating the proportion of stratified held-out validation set to
        be extracted from the training set; or as an integer (default 5), indicating that the predictions
        are to be generated in a `k`-fold cross-validation manner (with this integer indicating the value
        for `k`); or as a tuple `(X,y)` defining the specific set of data to use for validation. Set to
        None when the method does not require any validation data, in order to avoid that some portion of
        the training data be wasted.
    :param num_warmup: number of warmup iterations for the MCMC sampler (default 500)
    :param num_samples: number of samples to draw from the posterior (default 1000)
    :param mcmc_seed: random seed for the MCMC sampler (default 0)
    :param confidence_level: float in [0,1] to construct a confidence region around the point estimate (default 0.95)
    :param region: string, set to `intervals` for constructing confidence intervals (default), or to
        `ellipse` for constructing an ellipse in the probability simplex, or to `ellipse-clr` for
        constructing an ellipse in the Centered-Log Ratio (CLR) unconstrained space.
    :param bonferroni: bool (default False), whether to apply Bonferroni correction when
        `region='intervals'`. This parameter has no effect for ellipse-based regions.
    :param prior: an array-like with the alpha parameters of a Dirichlet prior, a scalar real value
        to be broadcast to all classes, or the string 'uniform' for a uniform, uninformative prior (default)
    """
    def __init__(self,
                 classifier: BaseEstimator=None,
                 fit_classifier=True,
                 val_split: int = 5,
                 num_warmup: int = 500,
                 num_samples: int = 1_000,
                 mcmc_seed: int = 0,
                 confidence_level: float = 0.95,
                 region: str = 'intervals',
                 bonferroni: bool = False,
                 temperature = 1., 
                 prior = 'uniform'):

        if num_warmup <= 0:
            raise ValueError(f'parameter {num_warmup=} must be a positive integer')
        if num_samples <= 0:
            raise ValueError(f'parameter {num_samples=} must be a positive integer')
        assert ((isinstance(prior, str) and prior == 'uniform') or
                isinstance(prior, Number) or
                (isinstance(prior, Iterable) and all(isinstance(v, Number) for v in prior))), \
            f'wrong type for {prior=}; expected "uniform", a real scalar, or an array-like of real values'

        bayesian = _get_bayesian_module()
        if bayesian.DEPENDENCIES_INSTALLED is False:
            raise ImportError("Auxiliary dependencies are required. "
                              "Run `$ pip install quapy[bayes]` to install them.")

        super().__init__(classifier, fit_classifier, val_split)
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.mcmc_seed = mcmc_seed
        self.confidence_level = confidence_level
        self.region = region
        self.bonferroni = bonferroni
        self.temperature = temperature
        self.prior = prior

        # Array of shape (n_classes, n_predicted_classes,) where entry (y, c) is the number of instances
        # labeled as class y and predicted as class c.
        # By default, this array is set to None and later defined as part of the `aggregation_fit` phase
        self._n_and_c_labeled = None

        # Dictionary with posterior samples, set when `aggregate` is provided.
        self._samples = None

    def aggregation_fit(self, classif_predictions, labels):
        """
        Estimates the misclassification rates.

        :param classif_predictions: array-like with the label predictions returned by the classifier
        :param labels: array-like with the true labels associated to each classifier prediction
        """
        pred_labels = classif_predictions
        true_labels = labels
        self._n_and_c_labeled = confusion_matrix(
            y_true=true_labels,
            y_pred=pred_labels,
            labels=self.classifier.classes_
        ).astype(float)

    def sample_from_posterior(self, classif_predictions):
        if self._n_and_c_labeled is None:
            raise ValueError("aggregation_fit must be called before sample_from_posterior")

        n_c_unlabeled = F.counts_from_labels(classif_predictions, self.classifier.classes_).astype(float)

        n_classes = len(self.classifier.classes_)
        if isinstance(self.prior, str) and self.prior == 'uniform':
            alpha = np.ones(n_classes, dtype=float)
        elif isinstance(self.prior, Number):
            alpha = np.full(n_classes, float(self.prior), dtype=float)
        else:
            alpha = np.asarray(self.prior, dtype=float)
            if alpha.ndim != 1 or len(alpha) != n_classes:
                raise ValueError(
                    f'wrong shape for prior; expected {n_classes} values, found shape {alpha.shape}'
                )

        bayesian = _get_bayesian_module()
        self._samples = bayesian.sample_posterior_bayesianCC(
            n_c_unlabeled=n_c_unlabeled,
            n_y_and_c_labeled=self._n_and_c_labeled,
            num_warmup=self.num_warmup,
            num_samples=self.num_samples,
            alpha=alpha,
            temperature=self.temperature,
            seed=self.mcmc_seed,
        )
        return self._samples

    def get_prevalence_samples(self):
        if self._samples is None:
            raise ValueError("sample_from_posterior must be called before get_prevalence_samples")
        bayesian = _get_bayesian_module()
        return self._samples[bayesian.P_TEST_Y]

    def get_conditional_probability_samples(self):
        if self._samples is None:
            raise ValueError("sample_from_posterior must be called before get_conditional_probability_samples")
        bayesian = _get_bayesian_module()
        return self._samples[bayesian.P_C_COND_Y]

    def aggregate(self, classif_predictions):
        bayesian = _get_bayesian_module()
        samples = self.sample_from_posterior(classif_predictions)[bayesian.P_TEST_Y]
        return np.asarray(samples.mean(axis=0), dtype=float)

    def predict_conf(self, instances, confidence_level=None) -> (np.ndarray, ConfidenceRegionABC):
        if confidence_level is None:
            confidence_level = self.confidence_level
        classif_predictions = self.classify(instances)
        point_estimate = self.aggregate(classif_predictions)
        samples = self.get_prevalence_samples()  # available after calling "aggregate" function
        region = WithConfidenceABC.construct_region(samples, confidence_level=confidence_level, method=self.region, bonferroni=self.bonferroni)
        return point_estimate, region
    

class PQ(AggregativeSoftQuantifier, BinaryAggregativeQuantifier):
    """
    `Precise Quantifier: Bayesian distribution matching quantifier <https://arxiv.org/abs/2507.06061>,
    which is a variant of :class:`HDy` that calculates the posterior probability distribution
    over the prevalence vectors, rather than providing a point estimate.

    This method relies on extra dependencies, which have to be installed via:
    `$ pip install quapy[bayes]`

    :param classifier: a scikit-learn's BaseEstimator, or None, in which case the classifier is taken to be
        the one indicated in `qp.environ['DEFAULT_CLS']`
    :param val_split:  specifies the data used for generating classifier predictions. This specification
        can be made as float in (0, 1) indicating the proportion of stratified held-out validation set to
        be extracted from the training set; or as an integer (default 5), indicating that the predictions
        are to be generated in a `k`-fold cross-validation manner (with this integer indicating the value
        for `k`); or as a tuple `(X,y)` defining the specific set of data to use for validation. Set to
        None when the method does not require any validation data, in order to avoid that some portion of
        the training data be wasted.
    :param num_warmup: number of warmup iterations for the STAN sampler (default 500)
    :param num_samples: number of samples to draw from the posterior (default 1000)
    :param stan_seed: random seed for the STAN sampler (default 0)
    :param region: string, set to `intervals` for constructing confidence intervals (default), or to
        `ellipse` for constructing an ellipse in the probability simplex, or to `ellipse-clr` for
        constructing an ellipse in the Centered-Log Ratio (CLR) unconstrained space.
    :param bonferroni: bool (default False), whether to apply Bonferroni correction when
        `region='intervals'`. This parameter has no effect for ellipse-based regions.
    """
    def __init__(self,
                 classifier: BaseEstimator=None,
                 fit_classifier=True,
                 val_split: int = 5,
                 nbins: int = 4,
                 fixed_bins: bool = False,
                 num_warmup: int = 500,
                 num_samples: int = 1_000,
                 stan_seed: int = 0,
                 confidence_level: float = 0.95,
                 region: str = 'intervals',
                 bonferroni: bool = False):

        if num_warmup <= 0:
            raise ValueError(f'parameter {num_warmup=} must be a positive integer')
        if num_samples <= 0:
            raise ValueError(f'parameter {num_samples=} must be a positive integer')

        bayesian = _get_bayesian_module()
        if not bayesian.DEPENDENCIES_INSTALLED:
            raise ImportError("Auxiliary dependencies are required. "
                              "Run `$ pip install quapy[bayes]` to install them.")

        super().__init__(classifier, fit_classifier, val_split)
        
        self.nbins = nbins
        self.fixed_bins = fixed_bins
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.stan_seed = stan_seed
        self.stan_code = bayesian.load_stan_file()
        self.confidence_level = confidence_level
        self.region = region
        self.bonferroni = bonferroni

    def aggregation_fit(self, classif_predictions, labels):
        y_pred = classif_predictions[:, self.pos_label]

        # Compute bin limits
        if self.fixed_bins:
            # Uniform bins in [0,1]
            self.bin_limits = np.linspace(0, 1, self.nbins + 1)
        else:
            # Quantile bins
            self.bin_limits = np.quantile(y_pred, np.linspace(0, 1, self.nbins + 1))

        # Assign each prediction to a bin
        bin_indices = np.digitize(y_pred, self.bin_limits[1:-1], right=True)

        # Positive and negative masks
        pos_mask = (labels == self.pos_label)
        neg_mask = ~pos_mask

        # Count positives and negatives per bin
        self.pos_hist = np.bincount(bin_indices[pos_mask], minlength=self.nbins)
        self.neg_hist = np.bincount(bin_indices[neg_mask], minlength=self.nbins)

    def aggregate(self, classif_predictions):
        Px_test = classif_predictions[:, self.pos_label]
        test_hist, _ = np.histogram(Px_test, bins=self.bin_limits)
        bayesian = _get_bayesian_module()
        prevs = bayesian.pq_stan(
            self.stan_code, self.nbins, self.pos_hist, self.neg_hist, test_hist,
            self.num_samples, self.num_warmup, self.stan_seed
        ).flatten()
        self.prev_distribution = np.vstack([1-prevs, prevs]).T
        return self.prev_distribution.mean(axis=0)

    def aggregate_conf(self, predictions, confidence_level=None):
        if confidence_level is None:
            confidence_level = self.confidence_level
        point_estimate = self.aggregate(predictions)
        samples = self.prev_distribution
        region = WithConfidenceABC.construct_region(samples, confidence_level=confidence_level, method=self.region, bonferroni=self.bonferroni)
        return point_estimate, region

    def predict_conf(self, instances, confidence_level=None) -> (np.ndarray, ConfidenceRegionABC):
        predictions = self.classify(instances)
        return self.aggregate_conf(predictions, confidence_level=confidence_level)


# ---------------------------------------------------------------------------------------------------------------
# Gain-Some-Lose-Some (GSLS)
# ---------------------------------------------------------------------------------------------------------------

def _gsls_remain_exact(calib_hist, target_hist):
    """
    Exact solution to the GSLS fitting problem: finds the "remain" histogram `R` maximizing `a+b`, with
    `a = min_i C_i/R_i = 1-w_loss` and `b = min_i T_i/R_i = 1-w_gain` (minima over the bins with `R_i>0`).

    Restricting `R` to the bins `S` in which both histograms are non-zero, and writing `a=t*s`, `b=(1-t)*s`, the
    largest feasible `s` for a given `t` is `f(t) = sum_{i in S} min(C_i/t, T_i/(1-t))`. Since `f` is convex
    between consecutive breakpoints `t_i = C_i/(C_i+T_i)`, its maximum is attained at one of them. Any `R` not
    restricted to `S` yields `a=0` or `b=0`, hence `a+b<=1`, which is attained by `R=C`.

    :param calib_hist: np.ndarray, histogram (summing to 1) of the calibration posteriors
    :param target_hist: np.ndarray, histogram (summing to 1) of the target posteriors
    :return: np.ndarray, the remain histogram (summing to 1)
    """
    S = (calib_hist > 0) & (target_hist > 0)
    if np.any(S):
        c, t = calib_hist[S], target_hist[S]
        breakpoints = c / (c + t)
        f = np.minimum(c[None, :] / breakpoints[:, None], t[None, :] / (1 - breakpoints[:, None])).sum(axis=1)
        k = np.argmax(f)
        if f[k] > 1:
            a, b = breakpoints[k] * f[k], (1 - breakpoints[k]) * f[k]
            remain = np.zeros(len(calib_hist))
            remain[S] = np.minimum(c / a, t / b)
            return remain / remain.sum()
    return calib_hist / calib_hist.sum()


def _gsls_remain_slsqp(calib_hist, target_hist, random_state=0, n_restarts=10, max_iter=1500):
    """
    Fits the GSLS model as in the original implementation by Denham et al., i.e., by numerically maximizing
    `min(C/R) + min(T/R)` with SLSQP from `n_restarts` random initializations. The objective is non-smooth, and
    the optimizer often returns sub-optimal solutions; prefer :meth:`_gsls_remain_exact` unless the original
    behaviour is to be reproduced. Unlike the original code, unsuccessful runs are not treated as errors; the
    best solution across restarts is returned.
    """
    from scipy.optimize import minimize, Bounds

    S = (calib_hist > 0) & (target_hist > 0)
    if not np.any(S):
        return calib_hist / calib_hist.sum()
    c, t = calib_hist[S], target_hist[S]

    def neg_objective(r):
        nz = r != 0
        return -(np.min(c[nz] / r[nz]) + np.min(t[nz] / r[nz]))

    def neg_objective_jac(r):
        nz = r != 0
        r_nz, jac_nz = r[nz], np.zeros(nz.sum())
        for h in (c[nz], t[nz]):
            ratios = h / r_nz
            argmins = ratios == ratios.min()
            jac_nz[argmins] += h[argmins] / r_nz[argmins] ** 2
        jac = np.zeros_like(r)
        jac[nz] = jac_nz
        return jac

    rng = np.random.RandomState(random_state)
    best_r, best_value = None, np.inf
    for _ in range(n_restarts):
        result = minimize(
            neg_objective, x0=rng.dirichlet(np.ones(len(c))), jac=neg_objective_jac, method='SLSQP',
            bounds=Bounds(lb=0, ub=np.inf), options={'maxiter': max_iter},
            constraints={'type': 'eq', 'fun': lambda r: 1 - r.sum(), 'jac': lambda r: -np.ones_like(r)},
        )
        r = result.x / result.x.sum()
        value = neg_objective(r)
        if value < best_value:
            best_r, best_value = r, value

    remain = np.zeros(len(calib_hist))
    remain[S] = best_r
    return remain


def _gsls_complement_weight(mixture_hist, remain_hist):
    """
    Minimal weight `w` of the complementary component (loss or gain) in `mixture = (1-w)*remain + w*complement`.
    """
    nz = remain_hist > 0
    return float(np.clip(1 - np.min(mixture_hist[nz] / remain_hist[nz]), 0, 1))


def _gsls_count_pmf(target_posteriors, loss_weight, gain_weight):
    """
    Distribution of the number of positives in the target sample under the GSLS model: the count in the "source"
    is approximated by a Gaussian approximation of the Poisson-binomial over the target posteriors (rescaled to the
    size of the source); a number of positives is then lost (uniformly distributed among its feasible values) and a
    number of positives is gained (uniformly distributed in `[0, n_gain]`).

    :param target_posteriors: np.ndarray of shape `(n,)`, posteriors of the positive class in the target sample
    :param loss_weight: float in [0,1]
    :param gain_weight: float in [0,1]
    :return: np.ndarray of shape `(n+1,)`, the probability of each count
    """
    n = len(target_posteriors)
    if loss_weight == 1:  # losing all the source is equivalent to gaining all the target
        loss_weight, gain_weight = 0., 1.
    n_gain = int(round(n * gain_weight))
    n_remain = n - n_gain
    n_source = int(round(n_remain / (1 - loss_weight)))
    n_loss = n_source - n_remain

    # source
    source_pmf = np.zeros(n_source + 1)
    if n_source > 0:
        scale = n_source / n
        mean = target_posteriors.sum() * scale
        var = (target_posteriors * (1 - target_posteriors)).sum() * scale ** 2
        if var > 0:
            source_pmf = norm.pdf(np.arange(n_source + 1), loc=mean, scale=np.sqrt(var))
        if source_pmf.sum() > 0:
            source_pmf /= source_pmf.sum()
        else:
            # degenerate cases: the mass is split between the counts adjacent to the mean
            lo, hi = int(np.floor(mean)), min(int(np.ceil(mean)), n_source)
            source_pmf[hi] = mean - lo
            source_pmf[lo] += 1 - source_pmf[hi]
    else:
        source_pmf[0] = 1.

    # remain = source - loss: for s positives in the source, the number of remaining positives is uniformly
    # distributed in [max(0, s-n_loss), min(s, n_remain)]
    if n_loss == 0:
        remain_pmf = source_pmf
    else:
        s = np.arange(n_source + 1)
        lo, hi = np.maximum(0, s - n_loss), np.minimum(s, n_remain)
        w = source_pmf / (hi - lo + 1)
        diff = np.zeros(n_remain + 2)
        np.add.at(diff, lo, w)
        np.add.at(diff, hi + 1, -w)
        remain_pmf = np.cumsum(diff)[:-1]

    # target = remain + gain, with gain uniform in [0, n_gain] (convolution as a moving sum)
    if n_gain == 0:
        return remain_pmf
    cum = np.concatenate([[0.], np.cumsum(remain_pmf)])
    k = np.arange(n + 1)
    return (cum[np.minimum(k, n_remain) + 1] - cum[np.maximum(0, k - n_gain)]) / (n_gain + 1)


def _equal_tailed_interval(pmf, mass):
    """
    Equal-tailed interval (in counts) of a discrete distribution, at least as wide as the requested mass.
    """
    cdf = np.cumsum(pmf)
    low = int(np.searchsorted(cdf, (1 - mass) / 2, side='right'))
    high = min(int(np.searchsorted(cdf, (1 + mass) / 2, side='left')), len(pmf) - 1)
    return low, high


class GSLS(AggregativeSoftQuantifier, WithConfidenceABC):
    """
    Gain-Some-Lose-Some (GSLS) quantifier, proposed by Denham, Lai, Sinha, and Naeem in
    "Gain-Some-Lose-Some: Reliable Quantification Under General Dataset Shift" (IEEE ICDM 2021), and further
    analysed in `"Dynamic Quantification With Constrained Error Under Unknown General Dataset Shift"
    (IEEE TKDE 2024) <https://doi.org/10.1109/TKDE.2023.3349286>`_.

    GSLS produces class-wise prediction intervals meant to remain reliable under general dataset shift (i.e., not
    only under prior probability shift). For each class (in a one-vs-rest fashion), the histograms of posterior
    probabilities in the validation data and in the test sample are modelled as mixtures
    `val = (1-w_loss)*remain + w_loss*loss` and `test = (1-w_gain)*remain + w_gain*gain` sharing a common "remain"
    component, choosing the weights that minimize `w_loss + w_gain`. The interval is derived from the distribution
    of positive counts resulting from a PCC-like estimate from which an unknown number of positives is lost, and to
    which an unknown number of positives is gained. The point estimate is the mean of that distribution. In the
    binary case, the negative class mirrors the positive one; in the multiclass case, the class-wise means are
    normalized to sum to 1 (while the intervals are not).

    This is a re-implementation, not a wrapper of the authors' code. Unlike the original implementation, the
    weights are, by default, found exactly (see `solver`).

    :param classifier: a scikit-learn's BaseEstimator, or None, in which case the classifier is taken to be
        the one indicated in `qp.environ['DEFAULT_CLS']`
    :param fit_classifier: whether to train the learner (default is True). Set to False if the
        learner has been trained outside the quantifier.
    :param val_split: specifies the data used for generating the (calibration) posterior probabilities. This
        specification can be made as float in (0, 1) indicating the proportion of stratified held-out validation set
        to be extracted from the training set; or as an integer (default 5), indicating that the predictions
        are to be generated in a `k`-fold cross-validation manner (with this integer indicating the value
        for `k`); or as a tuple `(X,y)` defining the specific set of data to use for validation.
    :param nbins: number of bins of the histograms, or 'auto' (default) for `round(2*min(n_val, n_test)^(2/5))`
    :param equiprobable_bins: if True (default), the bin edges are the quantiles of the validation posteriors of
        each class; if False, the bins are equally spaced in [0, 1]
    :param solver: 'exact' (default) solves the fitting problem exactly and deterministically; 'slsqp' replicates
        the numerical optimization of the original implementation (SLSQP with random restarts), which often
        returns sub-optimal (i.e., larger) loss and gain weights, and hence wider intervals; this option is only
        meant for reproducing the original results
    :param confidence_level: float in (0, 1), the confidence level of the intervals (default 0.95)
    :param random_state: seed for the random restarts of the 'slsqp' solver (default 0)
    """

    SOLVERS = ['exact', 'slsqp']

    def __init__(self,
                 classifier: BaseEstimator = None,
                 fit_classifier=True,
                 val_split=5,
                 nbins='auto',
                 equiprobable_bins=True,
                 solver='exact',
                 confidence_level=0.95,
                 random_state=0):
        assert nbins == 'auto' or (isinstance(nbins, int) and nbins > 0), \
            f'unexpected value for {nbins=}; must be "auto" or a positive integer'
        assert solver in GSLS.SOLVERS, f'unknown {solver=}; valid ones are {GSLS.SOLVERS}'
        assert 0 < confidence_level < 1, f'{confidence_level=} must be in range(0,1)'
        super().__init__(classifier, fit_classifier, val_split)
        self.nbins = nbins
        self.equiprobable_bins = equiprobable_bins
        self.solver = solver
        self.confidence_level = confidence_level
        self.random_state = random_state

    def aggregation_fit(self, classif_predictions, labels):
        classif_predictions = np.asarray(classif_predictions, dtype=float)
        assert np.all((classif_predictions >= 0) & (classif_predictions <= 1)), \
            'posterior probabilities must lie in [0, 1]'
        self.val_posteriors_ = classif_predictions
        return self

    def _bin_edges(self, val_posteriors, nbins):
        if not self.equiprobable_bins:
            return np.linspace(0, 1, nbins + 1)
        edges = np.unique(np.quantile(val_posteriors, np.linspace(0, 1, nbins + 1)))
        if len(edges) < 2:
            return np.array([0., 1.])
        edges[0], edges[-1] = 0., 1.
        return edges

    def _quantify_class(self, val_posteriors, test_posteriors, confidence_level):
        """
        Returns the point estimate and the interval (as proportions) for one class (one-vs-rest)
        """
        n = len(test_posteriors)
        nbins = self.nbins
        if nbins == 'auto':
            nbins = max(1, round(2 * min(len(val_posteriors), n) ** (2 / 5)))
        edges = self._bin_edges(val_posteriors, nbins)
        val_hist = np.histogram(val_posteriors, bins=edges)[0] / len(val_posteriors)
        test_hist = np.histogram(test_posteriors, bins=edges)[0] / n

        if self.solver == 'exact':
            remain_hist = _gsls_remain_exact(val_hist, test_hist)
        else:
            remain_hist = _gsls_remain_slsqp(val_hist, test_hist, random_state=self.random_state)
        loss_weight = _gsls_complement_weight(val_hist, remain_hist)
        gain_weight = _gsls_complement_weight(test_hist, remain_hist)
        # the weights are discretised to the sample size, as in the original implementation
        loss_weight, gain_weight = round(loss_weight * n) / n, round(gain_weight * n) / n

        pmf = _gsls_count_pmf(test_posteriors, loss_weight, gain_weight)
        mean = np.sum(pmf * np.arange(n + 1)) / n
        low, high = _equal_tailed_interval(pmf, confidence_level)
        return mean, low / n, high / n

    def aggregate_conf(self, classif_predictions, confidence_level=None):
        if confidence_level is None:
            confidence_level = self.confidence_level
        classif_predictions = np.asarray(classif_predictions, dtype=float)
        n_classes = classif_predictions.shape[1]
        means, lows, highs = np.zeros(n_classes), np.zeros(n_classes), np.zeros(n_classes)
        for c in ([1] if n_classes == 2 else range(n_classes)):
            means[c], lows[c], highs[c] = self._quantify_class(
                self.val_posteriors_[:, c], classif_predictions[:, c], confidence_level
            )
        if n_classes == 2:
            means[0], lows[0], highs[0] = 1 - means[1], 1 - highs[1], 1 - lows[1]
            point_estimate = means
        else:
            point_estimate = F.normalize_prevalence(means)
        region = ConfidenceIntervals.from_bounds(point_estimate, lows, highs, confidence_level=confidence_level)
        return point_estimate, region

    def aggregate(self, classif_predictions):
        point_estimate, _ = self.aggregate_conf(classif_predictions)
        return point_estimate

    def predict_conf(self, instances, confidence_level=None) -> (np.ndarray, ConfidenceRegionABC):
        predictions = self.classify(instances)
        return self.aggregate_conf(predictions, confidence_level=confidence_level)
