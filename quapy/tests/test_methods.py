import itertools
import inspect
import unittest

import numpy as np

from sklearn.linear_model import LogisticRegression

from quapy.method import AGGREGATIVE_METHODS, BINARY_METHODS, NON_AGGREGATIVE_METHODS
from quapy.method.non_aggregative import DFMrff, DMx, EDx, HDx
from quapy.method.aggregative import ACC, BBSEhard, BBSEsoft, DMy, EDy, EMQ, KDEyCS, LEIP, RLLS
from quapy.method.meta import Ensemble
from quapy.functional import check_prevalence_vector
from quapy.tests._synthetic import make_dataset
import quapy as qp

OPTIONAL_AGGREGATIVE_METHODS = {
    'BayesianCC',
    'BayesianKDEy',
    'BayesianMAPLS',
    'PQ',
    'RLLS',
    'LEIP',
}

OPTIONAL_NON_AGGREGATIVE_METHODS = {
    'DFMrff',
}


class TestMethods(unittest.TestCase):

    tiny_dataset_multiclass = make_dataset(
        n_train=140, n_test=40, n_classes=3, n_features=12, random_state=11, name='synthetic-multiclass'
    )
    tiny_dataset_binary = make_dataset(
        n_train=140, n_test=40, n_classes=2, n_features=12, random_state=13, name='synthetic-binary'
    )
    datasets = [tiny_dataset_binary, tiny_dataset_multiclass]

    def test_aggregative(self):
        for dataset in TestMethods.datasets:
            learner = LogisticRegression(max_iter=2000)
            learner.fit(*dataset.training.Xy)

            for model in AGGREGATIVE_METHODS:
                if model.__name__ in OPTIONAL_AGGREGATIVE_METHODS:
                    continue
                if not dataset.binary and model in BINARY_METHODS:
                    continue

                kwargs = {'fit_classifier': False}
                if 'val_split' in inspect.signature(model.__init__).parameters:
                    kwargs['val_split'] = None
                q = model(learner, **kwargs)
                q.fit(*dataset.training.Xy)
                estim_prevalences = q.predict(dataset.test.X)
                self.assertTrue(check_prevalence_vector(estim_prevalences))

    def test_non_aggregative(self):
        for dataset in TestMethods.datasets:
            for model in NON_AGGREGATIVE_METHODS:
                if model.__name__ in OPTIONAL_NON_AGGREGATIVE_METHODS:
                    continue
                if not dataset.binary and model in BINARY_METHODS:
                    continue

                q = model()
                q.fit(*dataset.training.Xy)
                estim_prevalences = q.predict(dataset.test.X)
                self.assertTrue(check_prevalence_vector(estim_prevalences))

    def test_ensembles(self):
        qp.environ['SAMPLE_SIZE'] = 20

        def policy_supported(policy):
            if policy in {'ave', 'ptr', 'ds'}:
                return True
            err = qp.error.from_name(policy)
            required = [
                p for p in inspect.signature(err).parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is inspect._empty
            ]
            return len(required) <= 2

        base_quantifier = ACC(LogisticRegression(max_iter=2000))
        for dataset, policy in itertools.product(TestMethods.datasets, Ensemble.VALID_POLICIES):
            if not policy_supported(policy):
                continue
            if not dataset.binary and policy == 'ds':
                continue

            ensemble = Ensemble(quantifier=base_quantifier, size=3, policy=policy, n_jobs=1)
            ensemble.fit(*dataset.training.Xy)
            estim_prevalences = ensemble.predict(dataset.test.instances)
            self.assertTrue(check_prevalence_vector(estim_prevalences))

    def test_histnetq(self):
        try:
            import torch
        except ModuleNotFoundError:
            print('the torch package is not installed; skipping unit test for HistNetQ')
            return

        from quapy.method.meta import HistNetQ
        from quapy.protocol import UPP

        for dataset in TestMethods.datasets:
            model = HistNetQ(
                bag_size=20, n_bags_train=10, n_bags_val=5, train_epochs=2, patience=1, batch_size=2,
                device='cpu', checkpointdir='./checkpoint_test_histnetq'
            )
            model.fit(*dataset.training.Xy)
            estim_prevalences = model.predict(dataset.test.X)
            self.assertTrue(check_prevalence_vector(estim_prevalences))

            # fit_from_samples: simulate a scenario in which only pre-built samples (no instance labels)
            # are available for training, as is the case, e.g., for LeQua's SamplesFromDir protocol
            given_samples = UPP(dataset.training, sample_size=20, repeats=8, random_state=1)
            val_samples = UPP(dataset.training, sample_size=20, repeats=4, random_state=2)
            model2 = HistNetQ(
                bag_size=20, train_epochs=2, patience=1, batch_size=2, device='cpu',
                checkpointdir='./checkpoint_test_histnetq'
            )
            model2.fit_from_samples(given_samples, val_protocol=val_samples, mix_bags=True)
            estim_prevalences2 = model2.predict(dataset.test.X)
            self.assertTrue(check_prevalence_vector(estim_prevalences2))

    def test_gmnet(self):
        try:
            import torch
            import geotorch
        except ModuleNotFoundError:
            print('the torch and/or geotorch packages are not installed; skipping unit test for GMNet')
            return

        from quapy.method.meta import GMNet
        from quapy.protocol import UPP

        for dataset in TestMethods.datasets:
            # single GM layer, no CKA regularization
            model = GMNet(
                bag_size=20, n_bags_train=10, n_bags_val=5, train_epochs=2, patience=1, batch_size=2,
                device='cpu', checkpointdir='./checkpoint_test_gmnet'
            )
            model.fit(*dataset.training.Xy)
            estim_prevalences = model.predict(dataset.test.X)
            self.assertTrue(check_prevalence_vector(estim_prevalences))

            # multiple GM layers + CKA regularization, and fit_from_samples
            given_samples = UPP(dataset.training, sample_size=20, repeats=8, random_state=1)
            val_samples = UPP(dataset.training, sample_size=20, repeats=4, random_state=2)
            model2 = GMNet(
                n_gm_layers=2, num_gaussians=3, gaussian_dimensions=4, cka_regularization=0.1,
                bag_size=20, train_epochs=2, patience=1, batch_size=2, device='cpu',
                checkpointdir='./checkpoint_test_gmnet'
            )
            model2.fit_from_samples(given_samples, val_protocol=val_samples, mix_bags=True)
            estim_prevalences2 = model2.predict(dataset.test.X)
            self.assertTrue(check_prevalence_vector(estim_prevalences2))

    def test_composable(self):
        try:
            from quapy.method.composable import check_compatible_qunfold_version
            from quapy.method.composable import (
                ComposableQuantifier,
                LeastSquaresLoss,
                HellingerSurrogateLoss,
                ClassRepresentation,
                HistogramRepresentation,
                CVClassifier,
            )
        except ImportError:
            return

        composable_methods = [
            ComposableQuantifier(
                LeastSquaresLoss(),
                ClassRepresentation(CVClassifier(LogisticRegression()))
            ),
            ComposableQuantifier(
                HellingerSurrogateLoss(),
                HistogramRepresentation(
                    3,
                    preprocessor=ClassRepresentation(CVClassifier(LogisticRegression()))
                )
            ),
        ]

        if check_compatible_qunfold_version():
            for dataset in TestMethods.datasets:
                for q in composable_methods:
                    q.fit(*dataset.training.Xy)
                    estim_prevalences = q.predict(dataset.test.X)
                    self.assertTrue(check_prevalence_vector(estim_prevalences))
        else:
            from quapy.method.composable import __old_version_message
            print(__old_version_message)

    def test_rlls(self):
        try:
            import cvxpy  # noqa: F401
        except ImportError:
            return

        dataset = TestMethods.tiny_dataset_multiclass
        q = RLLS(LogisticRegression(max_iter=2000), val_split=3)
        q.fit(*dataset.training.Xy)
        estim_prevalences = q.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(estim_prevalences))


    def test_leip(self):
        dataset = TestMethods.tiny_dataset_multiclass
        q = LEIP(LogisticRegression(max_iter=2000), val_split=3)
        q.fit(*dataset.training.Xy)
        estim_prevalences = q.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(estim_prevalences))

    def test_leip_fixed_tau(self):
        dataset = TestMethods.tiny_dataset_binary
        q = LEIP(LogisticRegression(max_iter=2000), val_split=None, tau=0.6)
        q.fit(*dataset.training.Xy)
        estim_prevalences = q.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(estim_prevalences))

    def test_bbse(self):
        dataset = TestMethods.tiny_dataset_multiclass
        for cls in (BBSEhard, BBSEsoft):
            for solver in ('minimize', 'exact-raise', 'exact-cc'):
                q = cls(LogisticRegression(max_iter=2000), val_split=3, solver=solver)
                q.fit(*dataset.training.Xy)
                estim_prevalences = q.predict(dataset.test.X)
                self.assertTrue(check_prevalence_vector(estim_prevalences))

    def test_edy(self):
        dataset = TestMethods.tiny_dataset_multiclass
        q = EDy(LogisticRegression(max_iter=2000), val_split=3)
        q.fit(*dataset.training.Xy)
        estim_prevalences = q.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(estim_prevalences))

    def test_edx(self):
        dataset = TestMethods.tiny_dataset_multiclass
        q = EDx()
        q.fit(*dataset.training.Xy)
        estim_prevalences = q.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(estim_prevalences))

    def test_dfmrff(self):
        try:
            import qunfold  # noqa: F401
        except ImportError:
            return

        dataset = TestMethods.tiny_dataset_multiclass
        q = DFMrff(n_rff=50)
        q.fit(*dataset.training.Xy)
        estim_prevalences = q.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(estim_prevalences))


    def test_dmy_noncanonical_labels(self):
        dataset = TestMethods.tiny_dataset_multiclass
        label_names = np.asarray(['class-a', 'class-c', 'class-z'])
        y_train = label_names[dataset.training.y]
        y_test = label_names[dataset.test.y]

        q = DMy(LogisticRegression(max_iter=2000), val_split=3)
        q.fit(dataset.training.X, y_train)
        estim_prevalences = q.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(estim_prevalences))
        self.assertEqual(len(estim_prevalences), len(np.unique(y_test)))


    def test_dmx_noncanonical_labels(self):
        dataset = TestMethods.tiny_dataset_multiclass
        label_names = np.asarray(['class-a', 'class-c', 'class-z'])
        y_train = label_names[dataset.training.y]

        q = DMx()
        q.fit(dataset.training.X, y_train)
        estim_prevalences = q.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(estim_prevalences))
        self.assertEqual(len(estim_prevalences), len(np.unique(y_train)))

    def test_kdeycs_noncanonical_labels(self):
        dataset = TestMethods.tiny_dataset_multiclass
        label_names = np.asarray(['class-a', 'class-c', 'class-z'])
        y_train = label_names[dataset.training.y]

        q = KDEyCS(LogisticRegression(max_iter=2000), val_split=3)
        q.fit(dataset.training.X, y_train)
        estim_prevalences = q.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(estim_prevalences))
        self.assertEqual(len(estim_prevalences), len(np.unique(y_train)))

    def test_emq_calibration_noncanonical_labels(self):
        # relabeling the classes (keeping their order) must not change the calibrated estimate
        try:
            import abstention
        except ImportError:
            self.skipTest('abstention not installed')
        dataset = TestMethods.tiny_dataset_multiclass
        estims = []
        for label_names in [np.arange(3), np.asarray([-1, 0, 1]), np.asarray([1, 4, 7])]:
            q = EMQ(LogisticRegression(max_iter=2000), calib='bcts', val_split=3, on_calib_error='raise')
            q.fit(dataset.training.X, label_names[dataset.training.y])
            estims.append(q.predict(dataset.test.X))
        for estim in estims[1:]:
            np.testing.assert_allclose(estim, estims[0])


    def test_historical_distribution_matching_presets(self):
        dataset = TestMethods.tiny_dataset_binary

        hdy = DMy.HDy(LogisticRegression(max_iter=2000), val_split=3)
        hdy.fit(*dataset.training.Xy)
        prev_hdy = hdy.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(prev_hdy))

        hdx = HDx()
        hdx.fit(*dataset.training.Xy)
        prev_hdx = hdx.predict(dataset.test.X)
        self.assertTrue(check_prevalence_vector(prev_hdx))


if __name__ == '__main__':
    unittest.main()
