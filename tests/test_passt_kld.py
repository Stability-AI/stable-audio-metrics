import os
import pickle
import tempfile
import unittest
from unittest.mock import patch

import torch

from src import passt_kld as metric


class PasstKldTest(unittest.TestCase):
    def score(self, predictions, no_ids=()):
        # Exercise the real cache reader and KL reduction without audio or a GPU.
        ids = list(range(len(predictions)))
        refs = {i: torch.tensor([0.8, 0.2]) for i in ids}
        with tempfile.TemporaryDirectory() as directory:
            cache = os.path.join(directory, 'reference.pkl')
            with open(cache, 'wb') as f:
                pickle.dump(refs, f)
            with patch.object(metric, 'get_basic_model'), patch.object(
                metric, 'return_probabilities', side_effect=predictions
            ):
                return metric.passt_kld(
                    ids, directory, load_ref_probabilities=cache, no_ids=no_ids
                )

    def test_all_predictions_failed(self):
        with self.assertRaisesRegex(ValueError, 'No valid audio pairs'):
            self.score([OSError('unreadable file'), OSError('missing file')])

    def test_all_ids_excluded(self):
        with self.assertRaisesRegex(ValueError, 'No valid audio pairs'):
            self.score([torch.tensor([0.6, 0.4])], no_ids=[0])

    def test_empty_ids(self):
        with self.assertRaisesRegex(ValueError, 'No valid audio pairs'):
            self.score([])

    def test_mean_uses_only_successful_pairs(self):
        a = torch.tensor([0.6, 0.4])
        b = torch.tensor([0.1, 0.9])
        ref = torch.tensor([0.8, 0.2]) + 1e-6
        expected = sum((q * (q.log() - ref.log())).sum() for q in (a, b)) / 2
        torch.testing.assert_close(self.score([a, b]), expected)
        torch.testing.assert_close(self.score([a, OSError('missing file'), b]), expected)
