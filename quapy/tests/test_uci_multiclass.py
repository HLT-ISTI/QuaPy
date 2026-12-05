import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quapy.data.datasets import fetch_UCIMulticlassLabelledCollection


def _bundle(features, targets):
    """Build a minimal stand-in for the object returned by ucimlrepo.fetch_ucirepo."""
    data = type("Data", (), {})()
    data.features = features
    data.targets = targets
    repo = type("Repo", (), {})()
    repo.data = data
    return repo


class UCIMulticlassCategoricalTest(unittest.TestCase):
    """Regression tests for issue #54: UCI multiclass datasets with non-numeric
    feature columns (e.g. abalone's 'Sex') must be one-hot encoded instead of
    raising 'could not convert string to float'."""

    def _load(self, name, features, targets):
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home, True)
        with patch("quapy.data.datasets._fetch_ucirepo",
                   return_value=_bundle(features, targets)):
            return fetch_UCIMulticlassLabelledCollection(
                name, data_home=home, min_class_support=1, standardize=False)

    def test_string_feature_is_encoded_instead_of_raising(self):
        # abalone's 'Sex' column is M/F/I; previously this raised ValueError.
        features = pd.DataFrame({
            "Sex": ["M", "F", "I", "M", "F", "I"],
            "Length": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        })
        targets = pd.DataFrame({"Rings": [10, 11, 12, 10, 11, 12]})
        data = self._load("abalone", features, targets)
        self.assertEqual(data.instances.dtype, np.float64)
        self.assertTrue(np.isfinite(data.instances).all())
        # Length stays one numeric column; Sex (3 levels) -> 2 dummies (drop_first).
        self.assertEqual(data.instances.shape, (6, 3))

    def test_numeric_columns_are_left_untouched(self):
        # A purely numeric dataset must keep its columns unchanged (no expansion).
        features = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        })
        targets = pd.DataFrame({"y": [0, 1, 2, 0, 1, 2]})
        data = self._load("yeast", features, targets)
        self.assertEqual(data.instances.shape, (6, 2))
        np.testing.assert_allclose(data.instances[:, 0], [1, 2, 3, 4, 5, 6])

    def test_named_poker_columns_are_still_dummified(self):
        # poker_hand (id=158) integer columns are categorical and must be expanded.
        cols = ["S1", "C1", "S2", "C2", "S3", "C3", "S4", "C4", "S5", "C5"]
        features = pd.DataFrame({c: [1, 2, 3, 1, 2, 3] for c in cols})
        targets = pd.DataFrame({"hand": [0, 1, 2, 0, 1, 2]})
        data = self._load("poker_hand", features, targets)
        self.assertEqual(data.instances.dtype, np.float64)
        # 10 integer columns, each 3 levels -> 2 dummies -> 20 columns.
        self.assertEqual(data.instances.shape[1], 20)
        self.assertTrue(np.isin(data.instances, [0.0, 1.0]).all())


if __name__ == "__main__":
    unittest.main()
