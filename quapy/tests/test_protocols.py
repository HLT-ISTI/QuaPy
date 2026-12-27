import unittest
import numpy as np

import quapy.functional
from quapy.data import LabelledCollection
from quapy.protocol import APP, NPP, UPP, DomainMixer, AbstractStochasticSeededProtocol, DirichletProtocol, \
    UniformShiftProtocol


def mock_labelled_collection(prefix=''):
    y = [0] * 250 + [1] * 250 + [2] * 250 + [3] * 250
    X = [prefix + str(i) + '-' + str(yi) for i, yi in enumerate(y)]
    return LabelledCollection(X, y, classes=sorted(np.unique(y)))


def samples_to_str(protocol):
    samples_str = ""
    for instances, prev in protocol():
        samples_str += f'{instances}\t{prev}\n'
    return samples_str


class TestProtocols(unittest.TestCase):

    def test_app_sanity_check(self):
        data = mock_labelled_collection()
        n_prevpoints = 101
        repeats = 10
        with self.assertRaises(RuntimeError):
            p = APP(data, sample_size=5, n_prevalences=n_prevpoints, repeats=repeats, random_state=42)
        n_combinations = \
            quapy.functional.num_prevalence_combinations(n_prevpoints, n_classes=data.n_classes, n_repeats=repeats)
        p = APP(data, sample_size=5, n_prevalences=n_prevpoints, random_state=42, sanity_check=n_combinations)
        p = APP(data, sample_size=5, n_prevalences=n_prevpoints, random_state=42, sanity_check=None)

    def test_app_replicate(self):
        data = mock_labelled_collection()
        p = APP(data, sample_size=5, n_prevalences=11, random_state=42)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

        p = APP(data, sample_size=5, n_prevalences=11)  # <- random_state is by default set to 0

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

    def test_app_not_replicate(self):
        data = mock_labelled_collection()
        p = APP(data, sample_size=5, n_prevalences=11, random_state=None)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertNotEqual(samples1, samples2)

        p = APP(data, sample_size=5, n_prevalences=11, random_state=42)
        samples1 = samples_to_str(p)
        p = APP(data, sample_size=5, n_prevalences=11, random_state=0)
        samples2 = samples_to_str(p)

        self.assertNotEqual(samples1, samples2)

    def test_app_number(self):
        data = mock_labelled_collection()
        p = APP(data, sample_size=100, n_prevalences=10, repeats=1)

        # surprisingly enough, for some n_prevalences the test fails, notwithstanding
        # everything is correct. The problem is that in function APP.prevalence_grid()
        # there is sometimes one rounding error that gets cumulated and
        # surpasses 1.0 (by a very small float value, 0.0000000000002 or the like)
        # so these tuples are mistakenly removed... I have tried with np.close, and
        # other workarounds, but eventually happens that there is some negative probability
        # in the sampling function...

        count = 0
        for _ in p():
            count+=1

        self.assertEqual(count, p.total())

    def test_npp_replicate(self):
        data = mock_labelled_collection()
        p = NPP(data, sample_size=5, repeats=5, random_state=42)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

        p = NPP(data, sample_size=5, repeats=5)  # <- random_state is by default set to 0

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

    def test_npp_not_replicate(self):
        data = mock_labelled_collection()
        p = NPP(data, sample_size=5, repeats=5, random_state=None)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertNotEqual(samples1, samples2)

        p = NPP(data, sample_size=5, repeats=5, random_state=42)
        samples1 = samples_to_str(p)
        p = NPP(data, sample_size=5, repeats=5, random_state=0)
        samples2 = samples_to_str(p)
        self.assertNotEqual(samples1, samples2)

    def test_kraemer_replicate(self):
        data = mock_labelled_collection()
        p = UPP(data, sample_size=5, repeats=10, random_state=42)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

        p = UPP(data, sample_size=5, repeats=10)  # <- random_state is by default set to 0

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

    def test_kraemer_not_replicate(self):
        data = mock_labelled_collection()
        p = UPP(data, sample_size=5, repeats=10, random_state=None)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertNotEqual(samples1, samples2)

    def test_kraemer_single_repeat(self):
        data = mock_labelled_collection()
        samples = list(UPP(data, sample_size=5, repeats=1)())
        self.assertEqual(len(samples), 1)
        self.assertEqual(len(samples[0][0]), 5)

    def test_dirichlet_replicate(self):
        data = mock_labelled_collection()
        p = DirichletProtocol(data, alpha=[1, 2, 3, 4], sample_size=5, repeats=10, random_state=42)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

        p = DirichletProtocol(data, alpha=[1, 2, 3, 4], sample_size=5, repeats=10, random_state=0)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

    def test_dirichlet_not_replicate(self):
        data = mock_labelled_collection()
        p = DirichletProtocol(data, alpha=[1, 2, 3, 4], sample_size=5, repeats=10, random_state=None)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertNotEqual(samples1, samples2)

    def test_uniform_shift_replicate(self):
        data = mock_labelled_collection()
        q = [0.4, 0.3, 0.2, 0.1]
        for shift in ['ae', 'rae', 'kld', 'nmd', lambda p, q: np.abs(p - q).max()]:
            p = UniformShiftProtocol(data, reference_prev=q, shift=shift, sample_size=5, repeats=10, random_state=42)

            samples1 = samples_to_str(p)
            samples2 = samples_to_str(p)

            self.assertEqual(samples1, samples2)

    def test_uniform_shift_not_replicate(self):
        data = mock_labelled_collection()
        q = [0.4, 0.3, 0.2, 0.1]
        p = UniformShiftProtocol(data, reference_prev=q, shift='ae', sample_size=5, repeats=10, random_state=None)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertNotEqual(samples1, samples2)

    def test_uniform_shift_binary_analytic(self):
        # in the binary case, with AE as the shift measure, the shift is |p-q| and the largest attainable shift
        # is max(q, 1-q); the shift must be uniform in [0, max_shift * max(q, 1-q)], and shifts larger than
        # min(q, 1-q) can only be realized on one side of q
        q = np.array([0.3, 0.7])
        max_shift = 0.95
        with quapy.util.temp_seed(0):
            prevs = quapy.functional.uniform_shift_sampling(q, lambda p: quapy.error.ae(p, q), max_shift=max_shift,
                                                            size=20000)
        shift = np.abs(prevs[:, 0] - q[0])
        s_cap = max_shift * max(q[0], 1 - q[0])
        self.assertTrue(np.all(shift <= s_cap + 1e-6))
        self.assertTrue(np.allclose(prevs.sum(axis=1), 1))
        hist, _ = np.histogram(shift, bins=10, range=(0, s_cap))
        self.assertTrue(np.all(np.abs(hist / len(shift) - 0.1) < 0.02))
        low_shift = shift <= q[0]
        self.assertAlmostEqual(np.mean(prevs[low_shift, 0] < q[0]), 0.5, delta=0.05)
        self.assertTrue(np.all(prevs[~low_shift, 0] > q[0]))

    def test_uniform_shift_multiclass_uniform(self):
        # the shift must be uniform in [0, max_shift * s_max] for any number of classes and any shift measure
        for n_classes in [3, 10]:
            q = np.full(n_classes, 1 / n_classes)
            for shift_fn in [lambda p, q: quapy.error.ae(p, q), lambda p, q: quapy.error.kld(p, q, eps=1e-3)]:
                s_max = max(shift_fn(v, q) for v in np.eye(n_classes))
                with quapy.util.temp_seed(0):
                    prevs = quapy.functional.uniform_shift_sampling(q, lambda p: shift_fn(p, q), max_shift=0.9,
                                                                    size=5000)
                shift = np.asarray([shift_fn(p, q) for p in prevs])
                self.assertTrue(np.all(shift <= 0.9 * s_max + 1e-6))
                self.assertTrue(np.allclose(prevs.sum(axis=1), 1))
                self.assertTrue(np.all(prevs >= 0))
                hist, _ = np.histogram(shift, bins=10, range=(0, 0.9 * s_max))
                self.assertTrue(np.all(np.abs(hist / len(shift) - 0.1) < 0.03))

    def test_uniform_shift_band(self):
        # with min_shift>0 the shift is uniform within [min_shift, max_shift] * s_max; contiguous bands partition
        # the full range
        q = np.array([0.5, 0.3, 0.2])
        shift_fn = lambda p: quapy.error.ae(p, q)
        s_max = max(shift_fn(v) for v in np.eye(3))
        for lo, hi in [(0, 0.33), (0.33, 0.66), (0.66, 0.95)]:
            with quapy.util.temp_seed(0):
                prevs = quapy.functional.uniform_shift_sampling(q, shift_fn, max_shift=hi, min_shift=lo, size=3000)
            shift = np.asarray([shift_fn(p) for p in prevs])
            self.assertTrue(np.all(shift >= lo * s_max - 1e-6))
            self.assertTrue(np.all(shift <= hi * s_max + 1e-6))
            hist, _ = np.histogram(shift, bins=5, range=(lo * s_max, hi * s_max))
            self.assertTrue(np.all(np.abs(hist / len(shift) - 0.2) < 0.03))
        with self.assertRaises(AssertionError):
            quapy.functional.uniform_shift_sampling(q, shift_fn, max_shift=0.5, min_shift=0.5, size=1)
        data = mock_labelled_collection()
        with self.assertRaises(AssertionError):
            UniformShiftProtocol(data, reference_prev=data.prevalence(), min_shift=0.9, max_shift=0.5, sample_size=5)

    def test_uniform_shift_protocol_prevalences(self):
        # the samples realize the requested prevalence (up to rounding) and the number of samples equals "repeats"
        data = mock_labelled_collection()
        q = data.prevalence()
        p = UniformShiftProtocol(data, reference_prev=q, shift='ae', max_shift=0.9, sample_size=100, repeats=200,
                                 random_state=0, return_type='labelled_collection')
        with quapy.util.temp_seed(0):
            expected_prevs = p.sample_prevalences()
        samples = list(p())
        self.assertEqual(len(samples), p.total())
        realized_prevs = np.asarray([s.prevalence() for s in samples])
        self.assertTrue(np.all(np.abs(realized_prevs - expected_prevs) <= 2 / 100))

    def test_covariate_shift_replicate(self):
        dataA = mock_labelled_collection('domA')
        dataB = mock_labelled_collection('domB')
        p = DomainMixer(dataA, dataB, sample_size=10, mixture_points=11, random_state=1)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

        p = DomainMixer(dataA, dataB, sample_size=10, mixture_points=11)  # <- random_state is by default set to 0

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertEqual(samples1, samples2)

    def test_covariate_shift_not_replicate(self):
        dataA = mock_labelled_collection('domA')
        dataB = mock_labelled_collection('domB')
        p = DomainMixer(dataA, dataB, sample_size=10, mixture_points=11, random_state=None)

        samples1 = samples_to_str(p)
        samples2 = samples_to_str(p)

        self.assertNotEqual(samples1, samples2)

    def test_no_seed_init(self):
        class NoSeedInit(AbstractStochasticSeededProtocol):
            def __init__(self):
                self.data = mock_labelled_collection()

            def samples_parameters(self):
                # return a matrix containing sampling indexes in the rows
                return np.random.randint(0, len(self.data), 10*10).reshape(10, 10)

            def sample(self, params):
                index = np.unique(params)
                return self.data.sampling_from_index(index)

        p = NoSeedInit()

        # this should raise a ValueError, since the class is said to be AbstractStochasticSeededProtocol but the
        # random_seed has never been passed to super(NoSeedInit, self).__init__(random_seed)
        with self.assertRaises(ValueError):
            for sample in p():
                pass
            print('done')


if __name__ == '__main__':
    unittest.main()
