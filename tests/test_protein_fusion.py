"""Checks for trainable protein adaptation and DMFF sequence fusion."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from dynamol.data import AffinityDataset, collate
from dynamol.model import DynaMolDTA
from dynamol.engine import restore_model
from dynamol.molunet.utils import get_deg_from_list
from dynamol.smoke_data import create_fixture

ROOT = Path(__file__).resolve().parents[1]


class ProteinFusionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(14)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        csv, esm, contacts = create_fixture(temporary.name)
        self.data = AffinityDataset(csv, esm, contacts, ROOT / 'Vocab/smiles_vocab.pkl')
        self.config = json.loads((ROOT / 'config.json').read_text())
        self.config.update(protein_sequence_encoder=True, dmff_sequence_fusion=True)
        self.deg = get_deg_from_list(list(self.data.drugs.values()))

    def test_new_branches_receive_finite_nonzero_gradients(self):
        model = DynaMolDTA(self.config, self.deg).train()
        batch = collate([self.data[0], self.data[1]])
        prediction = model(batch)
        (prediction - batch['y']).square().mean().backward()
        for name in ('protein_sequence_encoder', 'protein_sequence_norm',
                     'sequence_ffn', 'sequence_projection'):
            with self.subTest(module=name):
                gradients = [p.grad for p in getattr(model, name).parameters()]
                self.assertTrue(gradients)
                self.assertTrue(all(g is not None and torch.isfinite(g).all()
                                    for g in gradients))
                self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)

    def test_short_sequence_is_independent_of_batch_padding(self):
        config = copy.deepcopy(self.config)
        config['pocket_mode'] = 'full_online'
        model = DynaMolDTA(config, self.deg).eval()
        short = collate([self.data[0]])
        mixed = collate([self.data[0], self.data[1]])
        self.assertLess(short['protein_mask'].shape[1], mixed['protein_mask'].shape[1])
        encoded = []
        handle = model.protein_sequence_norm.register_forward_hook(
            lambda module, args, output: encoded.append(output.detach().clone()))
        self.addCleanup(handle.remove)
        with torch.no_grad():
            model(short)
            actual = model(mixed)
            perturbed = dict(mixed)
            perturbed['protein_esm'] = mixed['protein_esm'].clone()
            perturbed['protein_esm'][~mixed['protein_mask']] = 1000.
            padded_prediction = model(perturbed)
        length = int(short['protein_mask'].sum())
        torch.testing.assert_close(encoded[0][0, :length], encoded[1][0, :length],
                                   rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(padded_prediction, actual, rtol=0, atol=0)

    def test_checkpoint_restores_new_and_legacy_architectures(self):
        batch = collate([self.data[0], self.data[1]])
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as directory:
                config = copy.deepcopy(self.config)
                if legacy:
                    config.pop('protein_sequence_encoder')
                    config.pop('dmff_sequence_fusion')
                model = DynaMolDTA(config, self.deg).eval()
                path = Path(directory) / 'model.pt'
                torch.save({'format_version': 1, 'model_name': 'DynaMol-DTA',
                            'config': config, 'deg': self.deg, 'vocab_size': 46,
                            'state_dict': model.state_dict()}, path)
                restored, _ = restore_model(path)
                self.assertEqual(restored.use_protein_sequence_encoder, not legacy)
                self.assertEqual(restored.use_dmff_sequence_fusion, not legacy)
                with torch.no_grad():
                    torch.testing.assert_close(restored(batch), model(batch), rtol=0, atol=0)

    def test_each_change_can_be_enabled_independently(self):
        batch = collate([self.data[0], self.data[1]])
        for protein, fusion in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(protein=protein, fusion=fusion):
                config = copy.deepcopy(self.config)
                config.update(protein_sequence_encoder=protein, dmff_sequence_fusion=fusion)
                model = DynaMolDTA(config, self.deg).eval()
                with torch.no_grad():
                    prediction = model(batch)
                self.assertEqual(tuple(prediction.shape), (2,))
                self.assertTrue(torch.isfinite(prediction).all())


if __name__ == '__main__':
    unittest.main()
