import unittest
from unittest.mock import Mock

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from quapy.classification.calibration import (
    NBVSCalibration, BCTSCalibration, TSCalibration, VSCalibration, RecalibratedProbabilisticClassifierBase
)
from quapy.tests._synthetic import make_labelled_collection


class TestCalibration(unittest.TestCase):

    data = make_labelled_collection(n_samples=200, n_features=10, n_classes=3, random_state=23)

    def test_calibration_methods_fit_predict_proba(self):
        X, y = self.data.Xy
        for calib_cls in [NBVSCalibration, BCTSCalibration, TSCalibration, VSCalibration]:
            model = calib_cls(LogisticRegression(max_iter=2000), val_split=5)
            model.fit(X, y)
            posteriors = model.predict_proba(X)
            self.assertEqual(posteriors.shape, (len(y), self.data.n_classes))
            np.testing.assert_allclose(posteriors.sum(axis=1), 1.0, rtol=1e-5,
                                        err_msg=f'{calib_cls.__name__} posteriors do not sum to 1')
            predictions = model.predict(X)
            self.assertEqual(len(predictions), len(y))

    def test_calibration_with_float_val_split(self):
        X, y = self.data.Xy
        model = BCTSCalibration(LogisticRegression(max_iter=2000), val_split=0.3, random_state=0)
        model.fit(X, y)
        posteriors = model.predict_proba(X)
        self.assertEqual(posteriors.shape, (len(y), self.data.n_classes))

    def test_calibration_label_encoding(self):
        X, y = self.data.Xy
        for original, classes in [
            (y, np.array([0, 1, 2])),
            (y, np.array([-1, 0, 1])),
            (y, np.array([1, 4, 7])),
            (y, np.array(['alpha', 'beta', 'gamma'])),
            (y % 2, np.array([-1, 1])),
            (y % 2, np.array([False, True])),
        ]:
            labels = classes[original]
            for val_split in [3, 0.3]:
                with self.subTest(classes=classes, val_split=val_split):
                    calibrator = Mock(return_value=lambda posteriors: posteriors)
                    model = RecalibratedProbabilisticClassifierBase(
                        DummyClassifier(strategy='prior'), calibrator, val_split=val_split, random_state=0
                    )
                    model.fit(X, labels)
                    expected_labels = original
                    if isinstance(val_split, float):
                        _, _, _, expected_labels = train_test_split(
                            X, original, test_size=val_split, stratify=original, random_state=0
                        )
                    expected = np.eye(len(classes))[expected_labels]
                    np.testing.assert_array_equal(calibrator.call_args[0][1], expected)
                    np.testing.assert_array_equal(model.classes_, classes)
                    self.assertTrue(np.isin(model.predict(X), classes).all())

    def test_calibration_uses_classifier_class_order(self):
        X, y = self.data.Xy
        classifier = Mock(classes_=np.array([2, 0, 1]))
        classifier.predict_proba.side_effect = lambda data: np.tile([0.2, 0.3, 0.5], (len(data), 1))
        calibrator = Mock(return_value=lambda posteriors: posteriors)
        model = RecalibratedProbabilisticClassifierBase(
            classifier, calibrator, val_split=0.3, random_state=0
        )
        model.fit(X, y)
        _, _, _, yval = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
        np.testing.assert_array_equal(calibrator.call_args[0][1], np.eye(3)[yval][:, [2, 0, 1]])

    def test_holdout_without_every_class(self):
        y = np.repeat([0, 1, 2], [100, 10, 2])
        X = np.random.RandomState(0).normal(size=(len(y), 3))
        _, _, _, yval = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
        self.assertNotIn(2, yval)
        calibrator = Mock(return_value=lambda posteriors: posteriors)
        model = RecalibratedProbabilisticClassifierBase(
            DummyClassifier(strategy='prior'), calibrator, val_split=0.2, random_state=0
        )
        model.fit(X, y)
        posteriors, targets = calibrator.call_args[0]
        self.assertEqual(targets.shape, posteriors.shape)
        np.testing.assert_array_equal(targets, np.eye(3)[yval])
        calibrator.reset_mock()
        model = RecalibratedProbabilisticClassifierBase(
            DummyClassifier(strategy='prior'), calibrator, val_split=0.8, random_state=0
        )
        with self.assertRaises(ValueError):
            model.fit(X, y)
        calibrator.assert_not_called()


if __name__ == '__main__':
    unittest.main()
