import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.simplefilter("ignore", ConvergenceWarning)

from . import confidence
from . import _bayesian
from . import base
from . import aggregative
from . import non_aggregative
from . import meta


AGGREGATIVE_METHODS = {
    aggregative.CC,
    aggregative.ACC,
    aggregative.PCC,
    aggregative.PACC,
    aggregative.BBSEhard,
    aggregative.BBSEsoft,
    aggregative.RLLS,
    aggregative.EMQ,
    aggregative.HDy,
    aggregative.DyS,
    aggregative.SMM,
    aggregative.X,
    aggregative.T50,
    aggregative.MAX,
    aggregative.MS,
    aggregative.MS2,
    aggregative.DMy,
    aggregative.EDy,
    aggregative.KDEyML,
    aggregative.KDEyCS,
    aggregative.KDEyHD,
    aggregative.LEIP,
    # aggregative.OneVsAllAggregative,
    confidence.BayesianCC,
    _bayesian.BayesianKDEy,
    _bayesian.BayesianMAPLS,
    confidence.PQ,
    confidence.GSLS,
}

BINARY_METHODS = {
    aggregative.HDy,
    aggregative.DyS,
    aggregative.SMM,
    aggregative.X,
    aggregative.T50,
    aggregative.MAX,
    aggregative.MS,
    aggregative.MS2,
    confidence.PQ,
}

MULTICLASS_METHODS = {
    aggregative.CC,
    aggregative.ACC,
    aggregative.PCC,
    aggregative.PACC,
    aggregative.BBSEhard,
    aggregative.BBSEsoft,
    aggregative.RLLS,
    aggregative.EMQ,
    aggregative.EDy,
    aggregative.KDEyML,
    aggregative.KDEyCS,
    aggregative.KDEyHD,
    aggregative.LEIP,
    confidence.BayesianCC,
    _bayesian.BayesianKDEy,
    _bayesian.BayesianMAPLS,
    confidence.GSLS,
    non_aggregative.EDx,
}

NON_AGGREGATIVE_METHODS = {
    non_aggregative.MaximumLikelihoodPrevalenceEstimation,
    non_aggregative.DMx,
    non_aggregative.EDx,
    non_aggregative.DFMrff,
}

META_METHODS = {
    meta.Ensemble,
    meta.QuaNet,
    meta.HistNetQ,
    meta.GMNet
}

QUANTIFICATION_METHODS = AGGREGATIVE_METHODS | NON_AGGREGATIVE_METHODS | META_METHODS



