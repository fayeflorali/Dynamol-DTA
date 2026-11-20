"""Time two small KIBA epochs, including validation metrics and checkpoint writes."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dynamol.data import AffinityDataset, load_torch
from dynamol.engine import loader_for, run_epoch
from dynamol.model import DynaMolDTA
from comparison.protocol import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(2)
    seed_everything(0, True)
    device = f'cuda:{args.gpu}'
    reference = ROOT / 'runs/kiba_5fold_cosine_20261105_223537'
    split = json.loads((reference / 'splits/kiba_processed_300_add_range_pair_fold0.json').read_text())
    frame = pd.read_csv(ROOT.parent / 'DMFF-DTA-main1/kiba_processed_300_add_range.csv')
    # Disjoint samples from the existing train/val split. Never read test labels.
    train_ids = pd.Series(split['train']).sample(8192, random_state=0).tolist()
    val_ids = pd.Series(split['val']).sample(2048, random_state=1).tolist()
    csv = out / 'timing_sample.csv'
    frame.iloc[train_ids + val_ids].to_csv(csv, index=False)
    checkpoint = load_torch(reference / 'training/fold0/fold0.pt')
    config = checkpoint['config']
    data = AffinityDataset(csv, ROOT / 'esm2_embedding_kiba',
                           ROOT.parent / 'DMFF-DTA-main1/target_contact_map_kiba',
                           ROOT / 'Vocab/smiles_vocab.pkl')
    model = DynaMolDTA(config, checkpoint['deg'], checkpoint['vocab_size']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    train = loader_for(data, list(range(8192)), 128, 0, True, 0)
    val = loader_for(data, list(range(8192, 10240)), 128, 0)
    torch.cuda.synchronize(args.gpu)
    setup = time.perf_counter() - started
    print(json.dumps({'setup_seconds': setup, 'gpu': args.gpu}), flush=True)
    history = []
    for epoch in range(2):
        tick = time.perf_counter()
        tm, _, _ = run_epoch(model, train, device, optimizer)
        train_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        vm, _, _ = run_epoch(model, val, device)
        val_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'config': config, 'deg': checkpoint['deg'], 'vocab_size': checkpoint['vocab_size'],
                    'data_manifest': data.manifest, 'validation': vm,
                    'splits': {'train': train_ids, 'val': val_ids}, 'timing_only': True}, out / 'timing_checkpoint.pt')
        save_seconds = time.perf_counter() - tick
        row = dict(epoch=epoch + 1, train_seconds=train_seconds, val_seconds=val_seconds,
                   checkpoint_seconds=save_seconds, train_metrics=tm, val_metrics=vm)
        history.append(row)
        print(json.dumps(row), flush=True)
    result = dict(gpu=args.gpu, gpu_name=torch.cuda.get_device_name(args.gpu),
                  batch_size=128, workers=0, threads=2, train_rows=8192, val_rows=2048,
                  full_train_rows=len(split['train']), full_val_rows=len(split['val']),
                  setup_seconds=setup, history=history,
                  peak_cuda_allocated_gib=torch.cuda.max_memory_allocated(args.gpu) / 2**30,
                  total_seconds=time.perf_counter() - started)
    for row in history:
        row['estimated_full_epoch_seconds'] = (
            row['train_seconds'] * math.ceil(len(split['train']) / 128) / len(train) +
            row['val_seconds'] * math.ceil(len(split['val']) / 128) / len(val) + row['checkpoint_seconds'])
    (out / 'timing.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
