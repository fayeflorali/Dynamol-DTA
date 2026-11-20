"""Compare the frozen pre-optimization model with current code on real KIBA rows."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dynamol.data import AffinityDataset, collate, to_device, load_torch
from dynamol.model import DynaMolDTA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy', default=str(ROOT / 'runs/kiba_5fold_cosine_20261105_223537/source_dynamol/dynamol/model.py'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    spec = importlib.util.spec_from_file_location('dynamol._legacy', args.legacy)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    with tempfile.TemporaryDirectory() as directory:
        csv = Path(directory) / 'sample.csv'
        pd.read_csv(ROOT.parent / 'DMFF-DTA-main1/kiba_processed_300_add_range.csv').sample(
            128, random_state=0).to_csv(csv, index=False)
        data = AffinityDataset(csv, ROOT / 'esm2_embedding_kiba',
                               ROOT.parent / 'DMFF-DTA-main1/target_contact_map_kiba',
                               ROOT / 'Vocab/smiles_vocab.pkl')
        batch = to_device(collate([data[i] for i in range(len(data))]), args.device)
        checkpoint = load_torch(ROOT / 'runs/kiba_5fold_cosine_20261105_223537/training/fold0/fold0.pt')
        config, deg = checkpoint['config'], checkpoint['deg']
        old = legacy.DynaMolDTA(config, deg).to(args.device)
        new = DynaMolDTA(config, deg).to(args.device)
        old.load_state_dict(checkpoint['state_dict'])
        new.load_state_dict(old.state_dict())
        old.eval(); new.eval()
        with torch.no_grad():
            expected, actual = old(batch), new(batch)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        print('prediction_max_abs_diff', (actual - expected).abs().max().item(), flush=True)
        # cuDNN LSTM backward requires training mode. Reset RNGs so dropout
        # uses the same masks in both implementations.
        for model in (old, new):
            model.train()
            torch.manual_seed(123)
            torch.cuda.manual_seed_all(123)
            model.zero_grad(set_to_none=True)
            (model(batch) - batch['y']).square().mean().backward()
        for (name, a), (_, b) in zip(old.named_parameters(), new.named_parameters()):
            if a.grad is None or b.grad is None:
                assert a.grad is None and b.grad is None, name
            else:
                torch.testing.assert_close(a.grad, b.grad, rtol=2e-3, atol=2e-5, msg=name)
        print('gradient_check passed', flush=True)
        results = {}
        for name, model in [('legacy', old), ('optimized', new)]:
            model.train()
            def step():
                model.zero_grad(set_to_none=True)
                (model(batch) - batch['y']).square().mean().backward()
            for _ in range(3):
                step()
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(args.steps):
                step()
            torch.cuda.synchronize()
            results[name] = (time.perf_counter() - started) / args.steps
        print(json.dumps({'seconds_per_forward_backward': results,
                          'speedup': results['legacy'] / results['optimized']}, indent=2))
        pipeline = {}
        for name, model in [('legacy', old), ('optimized', new)]:
            model.load_state_dict(checkpoint['state_dict'])
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            def train_step():
                current = to_device(collate([data[i] for i in range(len(data))]), args.device)
                optimizer.zero_grad(set_to_none=True)
                loss = (model(current) - current['y']).square().mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss')
                loss.backward()
                optimizer.step()
            for _ in range(3):
                train_step()
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(args.steps):
                train_step()
            torch.cuda.synchronize()
            pipeline[name] = (time.perf_counter() - started) / args.steps
        print(json.dumps({'seconds_per_step_including_data_and_adam': pipeline,
                          'speedup': pipeline['legacy'] / pipeline['optimized']}, indent=2))


if __name__ == '__main__':
    main()
