import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from functools import lru_cache
from typing import Literal, Union, Callable
from numpy.typing import ArrayLike

import scipy
import numpy as np

import quapy as qp


# ------------------------------------------------------------------------------------------
# General utils
# ------------------------------------------------------------------------------------------

def classes_from_labels(labels):
    """
    Obtains a np.ndarray with the (sorted) classes
    :param labels: array-like with the instances' labels
    :return: a sorted np.ndarray with the class labels
    """
    classes = np.unique(labels)
    classes.sort()
    return classes


def num_classes_from_labels(labels):
    """
    Obtains the number of classes from an array-like of instance's labels
    :param labels: array-like with the instances' labels
    :return: int, the number of classes
    """
    return len(classes_from_labels(labels))

# ------------------------------------------------------------------------------------------
# Counter utils
# ------------------------------------------------------------------------------------------

def counts_from_labels(labels: ArrayLike, classes: ArrayLike) -> np.ndarray:
    """
    Computes the raw count values from a vector of labels.

    :param labels: array-like of shape `(n_instances,)` with the label for each instance
    :param classes: the class labels. This is needed in order to correctly compute the prevalence vector even when
        some classes have no examples.
    :return: ndarray of shape `(len(classes),)` with the raw counts for each class, in the same order
        as they appear in `classes`
    """
    if np.asarray(labels).ndim != 1:
        raise ValueError(f'param labels does not seem to be a ndarray of label predictions')
    unique, counts = np.unique(labels, return_counts=True)
    by_class = defaultdict(lambda:0, dict(zip(unique, counts)))
    counts = np.asarray([by_class[class_] for class_ in classes], dtype=int)
    return counts


def prevalence_from_labels(labels: ArrayLike, classes: ArrayLike):
    """
    Computes the prevalence values from a vector of labels.

    :param labels: array-like of shape `(n_instances,)` with the label for each instance
    :param classes: the class labels. This is needed in order to correctly compute the prevalence vector even when
        some classes have no examples.
    :return: ndarray of shape `(len(classes),)` with the class proportions for each class, in the same order
        as they appear in `classes`
    """
    counts = counts_from_labels(labels, classes)
    prevalences = counts.astype(float) / np.sum(counts)
    return prevalences


def prevalence_from_probabilities(posteriors: ArrayLike, binarize: bool = False):
    """
    Returns a vector of prevalence values from a matrix of posterior probabilities.

    :param posteriors: array-like of shape `(n_instances, n_classes,)` with posterior probabilities for each class
    :param binarize: set to True (default is False) for computing the prevalence values on crisp decisions (i.e.,
        converting the vectors of posterior probabilities into class indices, by taking the argmax).
    :return: array of shape `(n_classes,)` containing the prevalence values
    """
    posteriors = np.asarray(posteriors)
    if posteriors.ndim != 2:
        raise ValueError(f'param posteriors does not seem to be a ndarray of posterior probabilities')
    if binarize:
        predictions = np.argmax(posteriors, axis=-1)
        return prevalence_from_labels(predictions, np.arange(posteriors.shape[1]))
    else:
        prevalences = posteriors.mean(axis=0)
        prevalences /= prevalences.sum()
        return prevalences


def num_prevalence_combinations(n_prevpoints:int, n_classes:int, n_repeats:int=1) -> int:
    """
    Computes the number of valid prevalence combinations in the n_classes-dimensional simplex if `n_prevpoints` equally
    distant prevalence values are generated and `n_repeats` repetitions are requested.
    The computation comes down to calculating:

    .. math::
        \\binom{N+C-1}{C-1} \\times r

    where `N` is `n_prevpoints-1`, i.e., the number of probability mass blocks to allocate, `C` is the number of
    classes, and `r` is `n_repeats`. This solution comes from the
    `Stars and Bars <https://brilliant.org/wiki/integer-equations-star-and-bars/>`_ problem.

    :param int n_classes: number of classes
    :param int n_prevpoints: number of prevalence points.
    :param int n_repeats: number of repetitions for each prevalence combination
    :return: The number of possible combinations. For example, if `n_classes`=2, `n_prevpoints`=5, `n_repeats`=1,
        then the number of possible combinations are 5, i.e.: [0,1], [0.25,0.75], [0.50,0.50], [0.75,0.25],
        and [1.0,0.0]
    """
    N = n_prevpoints-1
    C = n_classes
    r = n_repeats
    return int(scipy.special.binom(N + C - 1, C - 1) * r)


def get_nprevpoints_approximation(combinations_budget:int, n_classes:int, n_repeats:int=1) -> int:
    """
    Searches for the largest number of (equidistant) prevalence points to define for each of the `n_classes` classes so
    that the number of valid prevalence values generated as combinations of prevalence points (points in a
    `n_classes`-dimensional simplex) do not exceed combinations_budget.

    :param int combinations_budget: maximum number of combinations allowed
    :param int n_classes: number of classes
    :param int n_repeats: number of repetitions for each prevalence combination
    :return: the largest number of prevalence points that generate less than combinations_budget valid prevalences
    """
    assert n_classes > 0 and n_repeats > 0 and combinations_budget > 0, 'parameters must be positive integers'
    n_prevpoints = 1
    while True:
        combinations = num_prevalence_combinations(n_prevpoints, n_classes, n_repeats)
        if combinations > combinations_budget:
            return n_prevpoints-1
        else:
            n_prevpoints += 1


# ------------------------------------------------------------------------------------------
# Prevalence vectors
# ------------------------------------------------------------------------------------------

def as_binary_prevalence(positive_prevalence: Union[float, ArrayLike], clip_if_necessary: bool=False) -> np.ndarray:
    """
    Helper that, given a float representing the prevalence for the positive class, returns a np.ndarray of two
    values representing a binary distribution.

    :param positive_prevalence: float or array-like of floats with the prevalence for the positive class
    :param bool clip_if_necessary: if True, clips the value in [0,1] in order to guarantee the resulting distribution
        is valid. If False, it then checks that the value is in the valid range, and raises an error if not.
    :return: np.ndarray of shape `(2,)`
    """
    positive_prevalence = np.asarray(positive_prevalence, float)
    if clip_if_necessary:
        positive_prevalence = np.clip(positive_prevalence, 0, 1)
    else:
        assert np.logical_and(0 <= positive_prevalence, positive_prevalence  <= 1).all(), \
            'the value provided is not a valid prevalence for the positive class'
    return np.asarray([1-positive_prevalence, positive_prevalence]).T


def strprev(prevalences: ArrayLike, prec: int=3) -> str:
    """
    Returns a string representation for a prevalence vector. E.g.,

    >>> strprev([1/3, 2/3], prec=2)
    >>> '[0.33, 0.67]'

    :param prevalences: array-like of prevalence values
    :param prec: int, indicates the float precision (number of decimal values to print)
    :return: string
    """
    return '['+ ', '.join([f'{p:.{prec}f}' for p in prevalences]) + ']'


def check_prevalence_vector(prevalences: ArrayLike, raise_exception: bool=False, tolerance: float=1e-08, aggr=True):
    """
    Checks that `prevalences` is a valid prevalence vector, i.e., it contains values in [0,1] and
    the values sum up to 1. In other words, verifies that the `prevalences` vectors lies in the
    probability simplex.

    :param ArrayLike prevalences: the prevalence vector, or vectors, to check
    :param bool raise_exception: whether to raise an exception if the vector (or any of the vectors) does
        not lie in the simplex (default False)
    :param float tolerance: error tolerance for the check `sum(prevalences) - 1 = 0`
    :param bool aggr: if True (default) returns one single bool (True if all prevalence vectors are valid,
        False otherwise), if False returns an array of bool, one for each prevalence vector
    :return: a single bool True if `prevalences` is a vector of prevalence values that lies on the simplex,
        or False otherwise; alternatively, if `prevalences` is a matrix of shape `(num_vectors, n_classes,)`
        then it returns one such bool for each prevalence vector
    """
    prevalences = np.asarray(prevalences)

    all_positive = prevalences>=0
    if not all_positive.all():
        if raise_exception:
            raise ValueError('some prevalence vectors contain negative numbers; '
                             'consider using the qp.functional.normalize_prevalence with '
                             'any method from ["clip", "mapsimplex", "softmax"]')

    all_close_1 = np.isclose(prevalences.sum(axis=-1), 1, atol=tolerance)
    if not all_close_1.all():
        if raise_exception:
            raise ValueError('some prevalence vectors do not sum up to 1; '
                             'consider using the qp.functional.normalize_prevalence with '
                             'any method from ["l1", "clip", "mapsimplex", "softmax"]')

    valid = np.logical_and(all_positive.all(axis=-1), all_close_1)
    if aggr:
        return valid.all()
    else:
        return valid


def uniform_prevalence(n_classes):
    """
    Returns a vector representing the uniform distribution for `n_classes`

    :param n_classes: number of classes
    :return: np.ndarray with all values 1/n_classes
    """
    assert isinstance(n_classes, int) and n_classes>0, \
        (f'param {n_classes} not understood; must be a positive integer representing the '
         f'number of classes ')
    return np.full(shape=n_classes, fill_value=1./n_classes)


def normalize_prevalence(prevalences: ArrayLike, method='l1'):
    """
    Normalizes a vector or matrix of prevalence values. The normalization consists of applying a L1 normalization in
    cases in which the prevalence values are not all-zeros, and to convert the prevalence values into `1/n_classes` in
    cases in which all values are zero.

    :param prevalences: array-like of shape `(n_classes,)` or of shape `(n_samples, n_classes,)` with prevalence values
    :param str method: indicates the normalization method to employ, options are:

        * `l1`: applies L1 normalization (default); a 0 vector is mapped onto the uniform prevalence
        * `clip`: clip values in [0,1] and then rescales so that the L1 norm is 1
        * `mapsimplex`: projects vectors onto the probability simplex. This implementation relies on
          `Mathieu Blondel's projection_simplex_sort <https://gist.github.com/mblondel/6f3b7aaad90606b98f71>`_
        * `softmax`: applies softmax to all vectors
        * `condsoftmax`: applies softmax only to invalid prevalence vectors

    :return: a normalized vector or matrix of prevalence values
    """
    if method in ['none', None]:
        return prevalences

    prevalences = np.asarray(prevalences, dtype=float)

    if method=='l1':
        normalized = l1_norm(prevalences)
        check_prevalence_vector(normalized, raise_exception=True)
    elif method=='clip':
        normalized = clip(prevalences)  # no need to check afterwards
    elif method=='mapsimplex':
        normalized = projection_simplex_sort(prevalences)
    elif method=='softmax':
        normalized = softmax(prevalences)
    elif method=='condsoftmax':
        normalized = condsoftmax(prevalences)
    else:
        raise ValueError(f'unknown {method=}, valid ones are ["l1", "clip", "mapsimplex", "softmax", "condsoftmax"]')

    return normalized


def l1_norm(prevalences: ArrayLike) -> np.ndarray:
    """
    Applies L1 normalization to the `unnormalized_arr` so that it becomes a valid prevalence
    vector. Zero vectors are mapped onto the uniform distribution. Raises an exception if
    the resulting vectors are not valid distributions. This may happen when the original
    prevalence vectors contain negative values. Use the `clip` normalization function
    instead to avoid this possibility.

    :param prevalences: array-like of shape `(n_classes,)` or of shape `(n_samples, n_classes,)` with prevalence values
    :return: np.ndarray representing a valid distribution
    """
    n_classes = prevalences.shape[-1]
    accum = prevalences.sum(axis=-1, keepdims=True)
    prevalences = np.true_divide(prevalences, accum, where=accum > 0, out=None)
    allzeros = accum.flatten() == 0
    if any(allzeros):
        if prevalences.ndim == 1:
            prevalences = np.full(shape=n_classes, fill_value=1. / n_classes)
        else:
            prevalences[allzeros] = np.full(shape=n_classes, fill_value=1. / n_classes)
    return prevalences


def clip(prevalences: ArrayLike) -> np.ndarray:
    """
    Clips the values in [0,1] and then applies the L1 normalization.

    :param prevalences: array-like of shape `(n_classes,)` or of shape `(n_samples, n_classes,)` with prevalence values
    :return: np.ndarray representing a valid distribution
    """
    clipped = np.clip(prevalences, 0, 1)
    normalized = l1_norm(clipped)
    return normalized


def projection_simplex_sort(unnormalized_arr: ArrayLike) -> np.ndarray:
    """Projects a point onto the probability simplex.

    The code is adapted from Mathieu Blondel's BSD-licensed
    `implementation <https://gist.github.com/mblondel/6f3b7aaad90606b98f71>`_
    (see function `projection_simplex_sort` in their repo) which is accompanying the paper

    Mathieu Blondel, Akinori Fujino, and Naonori Ueda.
    Large-scale Multiclass Support Vector Machine Training via Euclidean Projection onto the Simplex,
    ICPR 2014, `URL <http://www.mblondel.org/publications/mblondel-icpr2014.pdf>`_

    :param `unnormalized_arr`: point in n-dimensional space, shape `(n,)`
    :return: projection of `unnormalized_arr` onto the (n-1)-dimensional probability simplex, shape `(n,)`
    """
    unnormalized_arr = np.asarray(unnormalized_arr)
    n = len(unnormalized_arr)
    u = np.sort(unnormalized_arr)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(unnormalized_arr - theta, 0)


def softmax(prevalences: ArrayLike) -> np.ndarray:
    """
    Applies the softmax function to all vectors even if the original vectors were valid distributions.
    If you want to leave valid vectors untouched, use condsoftmax instead.

    :param prevalences: array-like of shape `(n_classes,)` or of shape `(n_samples, n_classes,)` with prevalence values
    :return: np.ndarray representing a valid distribution
    """
    normalized = scipy.special.softmax(prevalences, axis=-1)
    return normalized


def condsoftmax(prevalences: ArrayLike) -> np.ndarray:
    """
    Applies the softmax function only to vectors that do not represent valid distributions.

    :param prevalences: array-like of shape `(n_classes,)` or of shape `(n_samples, n_classes,)` with prevalence values
    :return: np.ndarray representing a valid distribution
    """
    invalid_idx = ~ check_prevalence_vector(prevalences, aggr=False, raise_exception=False)
    if isinstance(invalid_idx, np.bool_) and invalid_idx:
        # only one vector
        normalized = scipy.special.softmax(prevalences)
    else:
        prevalences = np.copy(prevalences)
        prevalences[invalid_idx] = scipy.special.softmax(prevalences[invalid_idx], axis=-1)
        normalized = prevalences
    return normalized


# ------------------------------------------------------------------------------------------
# Divergences
# ------------------------------------------------------------------------------------------

def HellingerDistance(P: np.ndarray, Q: np.ndarray) -> float:
    """
    Computes the Hellingher Distance (HD) between (discretized) distributions `P` and `Q`.
    The HD for two discrete distributions of `k` bins is defined as:

    .. math::
        HD(P,Q) = \\frac{ 1 }{ \\sqrt{ 2 } } \\sqrt{ \\sum_{i=1}^k ( \\sqrt{p_i} - \\sqrt{q_i} )^2 }

    :param P: real-valued array-like of shape `(k,)` representing a discrete distribution
    :param Q: real-valued array-like of shape `(k,)` representing a discrete distribution
    :return: float
    """
    return np.sqrt(np.sum((np.sqrt(P) - np.sqrt(Q))**2))


def TopsoeDistance(P: np.ndarray, Q: np.ndarray, epsilon: float=1e-20):
    """
    Topsoe distance between two (discretized) distributions `P` and `Q`.
    The Topsoe distance for two discrete distributions of `k` bins is defined as:

    .. math::
        Topsoe(P,Q) = \\sum_{i=1}^k \\left( p_i \\log\\left(\\frac{ 2 p_i + \\epsilon }{ p_i+q_i+\\epsilon }\\right) +
            q_i \\log\\left(\\frac{ 2 q_i + \\epsilon }{ p_i+q_i+\\epsilon }\\right) \\right)

    :param P: real-valued array-like of shape `(k,)` representing a discrete distribution
    :param Q: real-valued array-like of shape `(k,)` representing a discrete distribution
    :return: float
    """
    return np.sum(P*np.log((2*P+epsilon)/(P+Q+epsilon)) + Q*np.log((2*Q+epsilon)/(P+Q+epsilon)))


def AitchisonDistance(prevs_true, prevs_hat):
    """
    Computes the Aitchison distance between two prevalence vectors.
    The Aitchison distance between prevalence vectors :math:`p` and
    :math:`\\hat{p}` is computed as
    :math:`d_A(p,\\hat{p})=\\|\\mathrm{clr}(p)-\\mathrm{clr}(\\hat{p})\\|_2`,
    where :math:`\\mathrm{clr}(p)_i=\\log p_i-\\frac{1}{|\\mathcal{Y}|}
    \\sum_{j \\in \\mathcal{Y}} \\log p_j`.

    :param prevs_true: array-like with the true prevalence values
    :param prevs_hat: array-like with the predicted prevalence values
    :return: Aitchison distance
    """
    clr = CLRtransformation()
    return np.linalg.norm(clr(prevs_true) - clr(prevs_hat), axis=-1)


def get_divergence(divergence: Union[str, Callable]):
    """
    Guarantees that the divergence received as argument is a function. That is, if this argument is already
    a callable, then it is returned, if it is instead a string, then tries to instantiate the corresponding
    divergence from the string name.

    :param divergence: callable or string indicating the name of the divergence function
    :return: callable
    """
    if isinstance(divergence, str):
        if divergence=='HD':
            return HellingerDistance
        elif divergence=='topsoe':
            return TopsoeDistance
        elif divergence=='aitchison':
            return AitchisonDistance
        else:
            raise ValueError(f'unknown divergence {divergence}')
    elif callable(divergence):
        return divergence
    else:
        raise ValueError(f'argument "divergence" not understood; use a str or a callable function')


# ------------------------------------------------------------------------------------------
# Solvers
# ------------------------------------------------------------------------------------------

def argmin_prevalence(loss: Callable,
                      n_classes: int,
                      method: Literal["optim_minimize", "linear_search", "ternary_search"]='optim_minimize'):
    """
    Searches for the prevalence vector that minimizes a loss function.

    :param loss: callable, the function to minimize
    :param n_classes: int, number of classes
    :param method: string indicating the search strategy. Possible values are::
        'optim_minimize': uses scipy.optim
        'linear_search': carries out a linear search for binary problems in the space [0, 0.01, 0.02, ..., 1]
        'ternary_search': carries out a ternary search for binary problems in the interval [0,1]
    :return: np.ndarray, a prevalence vector
    """
    if method == 'optim_minimize':
        return optim_minimize(loss, n_classes)
    elif method == 'linear_search':
        return linear_search(loss, n_classes)
    elif method == 'ternary_search':
        return ternary_search(loss, n_classes)
    else:
        raise NotImplementedError()


def optim_minimize(loss: Callable, n_classes: int, x0='uniform', bounds='simplex', constraints='simplex', return_loss=False):
    """
    Searches for the optimal prevalence values, i.e., an `n_classes`-dimensional vector of the (`n_classes`-1)-simplex
    that yields the smallest lost. This optimization is carried out by means of a constrained search using scipy's
    SLSQP routine.

    :param loss: (callable) the function to minimize
    :param n_classes: (int) the number of classes, i.e., the dimensionality of the prevalence vector
    :param x0: initial solution; if the string 'uniform' is passed (default) then the initial solution is the
        uniform distribution; otherwise, a valid object must be provided
    :param bounds: the bounds of the search space; if the string `simplex` is passed (default) then the bounds
        of a simplex of appropriate dimension is instantiated; otherwise, a valid tuple must be provided
    :param constraints: the constraints of valid solutions; if the string `simplex` is passed (default) then the
        constraint that a point must lie on the simplex is assumed; otherwise, valid constrains must be provided
        (see scipy.optimize)
    :param return_loss: bool, if True, returns also the value of the loss (default is False).
    :return: (ndarray) the best prevalence vector found or a tuple which also contains the value of the loss
        if return_loss=True
    """
    from scipy import optimize

    if isinstance(x0, str) and x0=='uniform':
        # the initial point is set as the uniform distribution
        x0 = uniform_prevalence(n_classes=n_classes)

    if isinstance(bounds, str) and bounds=='simplex':
        # solutions are bounded to those contained in the unit-simplex
        bounds = tuple((0, 1) for _ in range(n_classes))  # values in [0,1]

    if isinstance(constraints, str) and constraints=='simplex':
        # the point must lie on the simplex
        constraints = ({'type': 'eq', 'fun': lambda x: 1 - sum(x)})  # values summing up to 1

    r = optimize.minimize(loss, x0=x0, method='SLSQP', bounds=bounds, constraints=constraints)
    
    if return_loss:
        return r.x, r.fun
    else:
        return r.x


def linear_search(loss: Callable, n_classes: int):
    """
    Performs a linear search for the best prevalence value in binary problems. The search is carried out by exploring
    the range [0,1] stepping by 0.01. This search is inefficient, and is added only for completeness (some of the
    early methods in quantification literature used it, e.g., HDy). A most powerful alternative is `optim_minimize`.

    :param loss: (callable) the function to minimize
    :param n_classes: (int) the number of classes, i.e., the dimensionality of the prevalence vector
    :return: (ndarray) the best prevalence vector found
    """
    assert n_classes==2, 'linear search is only available for binary problems'

    prev_selected, min_score = None, None
    for prev in prevalence_linspace(grid_points=100, repeats=1, smooth_limits_epsilon=0.0):
        score = loss(np.asarray([1 - prev, prev]))
        if min_score is None or score < min_score:
            prev_selected, min_score = prev, score

    return np.asarray([1 - prev_selected, prev_selected])


def ternary_search(loss: Callable, n_classes: int):
    """
    Performs a ternary search for the best prevalence value in binary problems.
    This search assumes the loss is unimodal over the interval [0,1].

    :param loss: (callable) the function to minimize
    :param n_classes: (int) the number of classes, i.e., the dimensionality of the prevalence vector
    :return: (ndarray) the best prevalence vector found
    """
    assert n_classes == 2, 'ternary search is only available for binary problems'

    left, right = 0., 1.
    tol = 1e-5
    while abs(right - left) >= tol:
        left_third = left + (right - left) / 3
        right_third = right - (right - left) / 3

        left_loss = loss(np.asarray([1 - left_third, left_third]))
        right_loss = loss(np.asarray([1 - right_third, right_third]))

        if left_loss < right_loss:
            right = right_third
        else:
            left = left_third

    prev = (left + right) / 2
    return np.asarray([1 - prev, prev])


# ------------------------------------------------------------------------------------------
# Sampling utils
# ------------------------------------------------------------------------------------------

def prevalence_linspace(grid_points:int=21, repeats:int=1, smooth_limits_epsilon:float=0.01) -> np.ndarray:
    """
    Produces an array of uniformly separated values of prevalence.
    By default, produces an array of 21 prevalence values, with
    step 0.05 and with the limits smoothed, i.e.:
    [0.01, 0.05, 0.10, 0.15, ..., 0.90, 0.95, 0.99]

    :param grid_points: the number of prevalence values to sample from the [0,1] interval (default 21)
    :param repeats: number of times each prevalence is to be repeated (defaults to 1)
    :param smooth_limits_epsilon: the quantity to add and subtract to the limits 0 and 1
    :return: an array of uniformly separated prevalence values
    """
    p = np.linspace(0., 1., num=grid_points, endpoint=True)
    p[0] += smooth_limits_epsilon
    p[-1] -= smooth_limits_epsilon
    if p[0] > p[1]:
        raise ValueError(f'the smoothing in the limits is greater than the prevalence step')
    if repeats > 1:
        p = np.repeat(p, repeats)
    return p


def uniform_prevalence_sampling(n_classes: int, size: int=1) -> np.ndarray:
    """
    Implements the `Kraemer algorithm <http://www.cs.cmu.edu/~nasmith/papers/smith+tromble.tr04.pdf>`_
    for sampling uniformly at random from the unit simplex. This implementation is adapted from this
    `post <https://cs.stackexchange.com/questions/3227/uniform-sampling-from-a-simplex>_`.

    :param n_classes: integer, number of classes (dimensionality of the simplex)
    :param size: number of samples to return
    :return: `np.ndarray` of shape `(size, n_classes,)` if `size>1`, or of shape `(n_classes,)` otherwise
    """
    if n_classes == 2:
        u = np.random.rand(size)
        u = np.vstack([1-u, u]).T
    else:
        u = np.random.rand(size, n_classes-1)
        u.sort(axis=-1)
        _0s = np.zeros(shape=(size, 1))
        _1s = np.ones(shape=(size, 1))
        a = np.hstack([_0s, u])
        b = np.hstack([u, _1s])
        u = b-a
    if size == 1:
        u = u.flatten()
    return u


uniform_simplex_sampling = uniform_prevalence_sampling


def uniform_shift_sampling(reference_prev: ArrayLike,
                           shift: Callable[[np.ndarray], float],
                           max_shift: float = 0.95,
                           min_shift: float = 0.,
                           size: int = 1,
                           max_attempts: int = 1000,
                           tol: float = 1e-9) -> np.ndarray:
    """
    Samples prevalence vectors so that the amount of shift with respect to a reference prevalence vector
    (e.g., the training prevalence) is uniformly distributed, as opposed to :meth:`uniform_prevalence_sampling`,
    in which the prevalence vectors themselves are uniformly distributed over the simplex (and the shift is not).

    The sampling proceeds as follows. A target shift :math:`s` is drawn uniformly at random in the interval
    :math:`[s_{max}\\cdot m_{min}, s_{max}\\cdot m_{max}]`, where :math:`s_{max}` is the largest shift attainable
    in the simplex and :math:`m_{min}`, :math:`m_{max}` are `min_shift` and `max_shift`. A direction is then drawn by sampling a point :math:`v` uniformly at random
    on the boundary of the simplex (i.e., a facet is chosen at random and a point is drawn uniformly within
    it), and extending the ray that starts at the reference prevalence :math:`q` and passes through
    :math:`v` up to the boundary of the simplex, at point :math:`v^*` (which coincides with :math:`v` whenever
    :math:`q` lies in the interior of the simplex). If the shift at :math:`v^*` is smaller than :math:`s`,
    the direction is rejected and a new one is drawn (the target shift is kept). Otherwise, the prevalence
    vector :math:`p=q+t(v^*-q)` with shift exactly :math:`s` is found by bisection on :math:`t\in[0,1]`.
    Since :math:`s` is drawn first and only the direction is subject to rejection, the shift of the returned
    prevalence vectors is exactly uniform in :math:`[s_{max}\\cdot m_{min}, s_{max}\\cdot m_{max}]`, irrespective of
    how the directions are proposed; the proposal only determines how the prevalence vectors are distributed among those that
    display the same amount of shift. In the binary case, this amounts to choosing either side of :math:`q`
    with equal probability whenever both sides can realize the target shift.

    Directions are proposed uniformly on the boundary in the first attempts; if these get rejected
    (which happens for large target shifts, that are attainable only along directions pointing towards
    some vertex of the simplex), the proposal is progressively concentrated towards the vertices by sampling
    :math:`v` within the facet from a Dirichlet distribution with decreasing concentration parameter. If no
    direction has been accepted after `max_attempts` attempts, the direction is taken towards a vertex that
    attains the target shift.

    The largest attainable shift :math:`s_{max}` is computed as the maximum shift over the vertices of the simplex,
    which is where the maximum of any convex shift measure (e.g., all the measures in :mod:`quapy.error`) is
    attained. The shift measure is only required to be continuous, with :math:`\mathrm{shift}(q)=0`; it need
    not be convex for the bisection to succeed, but in that case :math:`s_{max}` may be underestimated.

    :param reference_prev: array-like of shape `(n_classes,)`, the prevalence vector with respect to which
        the shift is measured (typically, the training prevalence)
    :param shift: a callable that receives a prevalence vector `p` (np.ndarray of shape `(n_classes,)`)
        and returns the amount of shift (a non-negative float) between `p` and the reference prevalence
    :param max_shift: float in (0,1), the fraction of the largest attainable shift up to which the coverage
        is uniform (default 0.95). The largest attainable shift is realized only by one vertex of the simplex
        (i.e., by a prevalence vector in which one class takes all the mass), so that generating samples with
        shift close to the maximum would amount to generating many degenerate samples. Values of `max_shift`
        close to 1 also increase the number of rejected directions.
    :param min_shift: float in [0,1), the fraction of the largest attainable shift from which the coverage
        is uniform (default 0). Must be smaller than `max_shift`. Together with `max_shift`, this parameter
        allows restricting the sampling to a band of shift values (e.g., low, mid, or high shift).
    :param size: number of prevalence vectors to return
    :param max_attempts: maximum number of directions to propose for a given target shift before falling back
        to a direction towards a vertex
    :param tol: tolerance of the bisection on the shift value
    :return: `np.ndarray` of shape `(size, n_classes,)` if `size>1`, or of shape `(n_classes,)` otherwise
    """
    q = np.asarray(reference_prev, dtype=float)
    assert q.ndim == 1 and np.isclose(q.sum(), 1) and np.all(q >= 0), \
        f'the reference prevalence {q} is not a valid prevalence vector'
    assert 0 < max_shift < 1, 'max_shift must be in the open interval (0,1)'
    assert 0 <= min_shift < max_shift, 'min_shift must be in [0, max_shift)'
    n_classes = len(q)

    vertices = np.eye(n_classes)
    vertex_shift = np.asarray([shift(v) for v in vertices], dtype=float)
    s_max = vertex_shift.max()
    assert s_max > 0, 'the shift measure is zero at every vertex of the simplex'
    s_low, s_high = min_shift * s_max, max_shift * s_max

    def to_boundary(v):
        # extends the ray from q through v up to the boundary of the simplex
        u = v - q
        neg = u < -1e-12
        if not np.any(neg):
            return None  # v == q (zero direction)
        t_max = np.min(q[neg] / -u[neg])
        return np.clip(q + t_max * u, 0, 1)

    def bisect(v_star, s):
        lo, hi = 0., 1.
        u = v_star - q
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if shift(q + mid * u) < s:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return np.clip(q + hi * u, 0, 1)

    def propose_boundary_point(alpha):
        # draws a point on a random facet of the simplex: uniformly if alpha==1, or concentrated towards the
        # vertices of the facet if alpha<1
        facet = np.random.randint(n_classes)
        if alpha == 1:
            w = uniform_prevalence_sampling(n_classes - 1, size=1)
        else:
            w = np.random.dirichlet(np.full(n_classes - 1, alpha))
        return np.insert(np.ravel(w), facet, 0.)

    # Dirichlet concentration schedule for the direction proposals: uniform (alpha=1) for the first attempts,
    # then progressively concentrated towards the vertices
    n_uniform_attempts = 10
    alpha_min = 1e-3

    prevs = np.empty((size, n_classes))
    for i in range(size):
        s = np.random.uniform(s_low, s_high)
        v_star = None
        for attempt in range(max_attempts):
            if attempt < n_uniform_attempts:
                v = propose_boundary_point(alpha=1)
            else:
                v = propose_boundary_point(alpha=max(alpha_min, 0.7 ** (attempt - n_uniform_attempts)))
            candidate = to_boundary(v)
            if candidate is not None and shift(candidate) >= s:
                v_star = candidate
                break
        if v_star is None:
            # fall back to a vertex that attains the target shift (the argmax vertex always does, since s < s_max)
            feasible = np.flatnonzero(vertex_shift >= s)
            v_star = vertices[np.random.choice(feasible)]
        prevs[i] = bisect(v_star, s)

    if size == 1:
        prevs = prevs.flatten()
    return prevs


# ------------------------------------------------------------------------------------------
# Adjustment
# ------------------------------------------------------------------------------------------

def solve_adjustment_binary(prevalence_estim: ArrayLike, tpr: float, fpr: float, clip: bool=True):
    """
    Implements the adjustment of ACC and PACC for the binary case. The adjustment for a prevalence estimate of the
    positive class `p` comes down to computing:

    .. math::
        ACC(p) = \\frac{ p - fpr }{ tpr - fpr }

    :param float prevalence_estim: the estimated value for the positive class (`p` in the formula)
    :param float tpr: the true positive rate of the classifier
    :param float fpr: the false positive rate of the classifier
    :param bool clip: set to True (default) to clip values that might exceed the range [0,1]
    :return: float, the adjusted count
    """

    den = tpr - fpr
    if den == 0:
        den += 1e-8
    adjusted = (prevalence_estim - fpr) / den
    if clip:
        adjusted = np.clip(adjusted, 0., 1.)
    return adjusted


# ------------------------------------------------------------------------------------------
# Transformations from Compositional analysis
# ------------------------------------------------------------------------------------------

class CompositionalTransformation(ABC):
    """
    Abstract class of transformations for compositional data.
    """

    EPSILON = 1e-12

    @abstractmethod
    def __call__(self, X):
        ...

    @abstractmethod
    def inverse(self, Z):
        ...


class CLRtransformation(CompositionalTransformation):
    """
    Centered log-ratio (CLR) transformation.
    """

    def __call__(self, X):
        X = np.asarray(X)
        X = qp.error.smooth(X, self.EPSILON)
        geometric_mean = np.exp(np.mean(np.log(X), axis=-1, keepdims=True))
        return np.log(X / geometric_mean)

    def inverse(self, Z):
        return scipy.special.softmax(Z, axis=-1)


class ILRtransformation(CompositionalTransformation):
    """
    Isometric log-ratio (ILR) transformation.
    """

    def __call__(self, X):
        X = np.asarray(X)
        X = qp.error.smooth(X, self.EPSILON)
        basis = self.get_V(X.shape[-1])
        return np.log(X) @ basis.T

    def inverse(self, Z):
        Z = np.asarray(Z)
        basis = self.get_V(Z.shape[-1] + 1)
        logp = Z @ basis
        p = np.exp(logp)
        return p / np.sum(p, axis=-1, keepdims=True)

    @lru_cache(maxsize=None)
    def get_V(self, k):
        helmert = np.zeros((k, k))
        for i in range(1, k):
            helmert[i, :i] = 1
            helmert[i, i] = -i
            helmert[i] = helmert[i] / np.sqrt(i * (i + 1))
        return helmert[1:, :]


def normalized_entropy(p):
    """
    Computes the normalized Shannon entropy of a prevalence vector.

    :param p: array-like prevalence vector summing to 1
    :return: float in [0,1]
    """
    p = np.asarray(p)
    entropy = scipy.stats.entropy(p)
    max_entropy = np.log(len(p))
    return np.clip(entropy / max_entropy, 0, 1)


def antagonistic_prevalence(p, strength=1):
    """
    Reflects a prevalence vector in ILR space and maps it back to the simplex.

    :param p: array-like prevalence vector
    :param strength: reflection strength in ILR space
    :return: prevalence vector in the simplex
    """
    ilr = ILRtransformation()
    z = ilr(p)
    z_ant = -strength * z
    return ilr.inverse(z_ant)


def in_simplex(x, atol=1e-8):
    """
    Checks whether points lie in the probability simplex.

    :param x: array-like of shape `(n_classes,)` or `(n_points, n_classes)`
    :param atol: numerical tolerance for the unit-sum check
    :return: boolean or boolean array
    """
    x = np.asarray(x)
    non_negative = np.all(x >= 0, axis=-1)
    sum_to_one = np.isclose(x.sum(axis=-1), 1.0, atol=atol)
    return non_negative & sum_to_one
