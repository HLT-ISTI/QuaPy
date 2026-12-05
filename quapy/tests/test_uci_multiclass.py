import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quapy.data.datasets import fetch_UCIMulticlassLabelledCollection


def _bundle(features, targets):
    data = type("Data", (), {})()
    data.features = features
    data.targets = targets
    repo = type("Repo", (), {})()
    repo.data = data
    return repo


class UCIMulticlassCategoricalTest(unittest.TestCase):
    def _load(self, name, features, targets):
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home, True)
        with patch("quapy.data.datasets._fetch_ucirepo", return_value=_bundle(features, targets)):
            return fetch_UCIMulticlassLabelledCollection(
                name,
                data_home=home,
                min_class_support=1,
                standardize=False,
            )

    def test_string_feature_is_encoded_instead_of_raising(self):
        # Abalone's Sex column is M/F/I. to_numpy(dtype=float64) used to raise
        # ValueError: could not convert string to float: 'M'
        features = pd.DataFrame({
            "Sex": ["M", "F", "I", "M", "F", "I"],
            "Length": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        })
        targets = pd.DataFrame({"Rings": [10, 11, 12, 10, 11, 12]})
        data = self._load("abalone", features, targets)
        self.assertEqual(data.instances.dtype, np.float64)
        # Sex has three levels; drop_first keeps two columns, plus Length.
        self.assertEqual(data.instances.shape, (6, 3))
        length = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        length_cols = [
            i for i in range(data.instances.shape[1])
            if np.allclose(data.instances[:, i], length)
        ]
        self.assertEqual(len(length_cols), 1)
        dummies = np.delete(data.instances, length_cols[0], axis=1)
        self.assertTrue(np.isin(dummies, [0.0, 1.0]).all())
        # drop_first removes one level, so the three sex values stay separable.
        codes = [tuple(row) for row in dummies]
        self.assertEqual(len(set(codes)), 3)
        self.assertTrue(np.isfinite(data.instances).all())

    def test_numeric_strings_stay_one_column(self):
        features = pd.DataFrame({
            "Age": ["10", "20", "30", "10", "20", "30"],
            "Score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        })
        targets = pd.DataFrame({"y": ["a", "b", "c", "a", "b", "c"]})
        data = self._load("yeast", features, targets)
        self.assertEqual(data.instances.shape[1], 2)
        np.testing.assert_allclose(data.instances[:, 0], [10, 20, 30, 10, 20, 30])

    def test_named_poker_columns_are_still_dummified(self):
        features = pd.DataFrame({
            "S1": [1, 2, 3, 1, 2, 3],
            "C1": [1, 1, 1, 2, 2, 2],
            "S2": [1, 1, 2, 2, 3, 3],
            "C2": [4, 5, 6, 4, 5, 6],
            "S3": [1, 2, 1, 2, 1, 2],
            "C3": [7, 8, 9, 7, 8, 9],
            "S4": [2, 3, 2, 3, 2, 3],
            "C4": [1, 2, 3, 1, 2, 3],
            "S5": [3, 3, 1, 1, 2, 2],
            "C5": [10, 11, 12, 10, 11, 12],
        })
        targets = pd.DataFrame({"hand": [0, 1, 2, 0, 1, 2]})
        data = self._load("poker_hand", features, targets)
        # Ten integer columns would stay width 10. Dummy-coding expands them.
        self.assertGreater(data.instances.shape[1], 10)
        self.assertEqual(data.instances.dtype, np.float64)
