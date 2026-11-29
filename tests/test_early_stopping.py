"""Validation-only early stopping, including best-weight restoration."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from dynamol.data import AffinityDataset
from dynamol.engine import train_folds
from dynamol.smoke_data import create_fixture

ROOT = Path(__file__).resolve().parents[1]


class TinyModel(nn.Module):
    def __init__(self, config, deg, vocab_size):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))
        self.config = copy.deepcopy(config)
        self.mode = config['pocket_mode']


class EarlyStoppingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        csv, esm, contacts = create_fixture(self.root)
        self.data = AffinityDataset(csv, esm, contacts, ROOT / 'Vocab/smiles_vocab.pkl')
        self.config = json.loads((ROOT / 'config.json').read_text())

    def run_training(self, validation_values, patience, epochs=None, warmup_epochs=0):
        values = iter(validation_values)
        tested_weights = []

        def fake_epoch(model, loader, device, optimizer=None, grad_clip=0.):
            if optimizer is not None:
                optimizer.zero_grad()
                model.weight.grad = torch.ones_like(model.weight)
                optimizer.step()
                with torch.no_grad():
                    model.weight.round_().sub_(1.)
                value = 1.
            elif len(loader.dataset) == 1:
                value = next(values)
            else:
                tested_weights.append(model.weight.item())
                value = 0.5
            return {'mse': value}, [1.], [model.weight.item()]

        output = self.root / 'training'
        with patch('dynamol.engine.DynaMolDTA', TinyModel), \
                patch('dynamol.engine.run_epoch', side_effect=fake_epoch):
            summary = train_folds(
                self.data, self.config, output, self.root / 'splits',
                folds=2, fold=0, epochs=epochs or len(validation_values),
                warmup_epochs=warmup_epochs, batch_size=2, scheduler='constant',
                allow_pair_overlap=True, early_stopping_patience=patience)
        return summary['folds'][0], tested_weights, output

    def test_stops_after_patience_and_tests_best_weights(self):
        result, weights, output = self.run_training([3., 2., 2., 4., 1.], 2)
        self.assertEqual(len(result['history']), 4)
        stage = result['stages'][0]
        self.assertEqual(stage['epochs_completed'], 4)
        self.assertEqual(stage['best_epoch'], 2)
        self.assertEqual(stage['best_val_mse'], 2.)
        self.assertTrue(stage['stopped_early'])
        self.assertEqual(weights, [-2.])
        protocol = json.loads((output / 'training_protocol.json').read_text())
        self.assertEqual(protocol['early_stopping_patience'], 2)
        checkpoint = torch.load(output / 'fold0.pt', weights_only=False)
        self.assertEqual(checkpoint['epoch'], 2)

    def test_improvement_resets_patience(self):
        result, weights, _ = self.run_training([3., 3., 2., 2., 2., 1.], 2)
        self.assertEqual(len(result['history']), 5)
        self.assertEqual(result['stages'][0]['best_epoch'], 3)
        self.assertEqual(weights, [-3.])

    def test_zero_patience_keeps_full_training(self):
        result, weights, _ = self.run_training([1., 2., 3., 4.], 0)
        self.assertEqual(len(result['history']), 4)
        self.assertFalse(result['stages'][0]['stopped_early'])
        self.assertEqual(weights, [-1.])

    def test_patience_resets_at_stage_transition(self):
        # Warmup stops at epoch 3; main receives its best weights, then improves.
        result, weights, _ = self.run_training(
            [2., 2., 2., 4., 3., 3., 3.], 2, epochs=6, warmup_epochs=5)
        self.assertEqual([s['epochs_completed'] for s in result['stages']], [3, 4])
        self.assertEqual([s['best_epoch'] for s in result['stages']], [1, 2])
        self.assertEqual(weights, [-3.])


if __name__ == '__main__':
    unittest.main()
