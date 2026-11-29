"""Train DynaMol-DTA using precomputed ESM-2 windows and full contact maps."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import torch
from dynamol.data import AffinityDataset
from dynamol.engine import train_folds

ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--esm-dir', required=True)
    parser.add_argument('--contact-dir', required=True)
    parser.add_argument('--vocab', default=str(ROOT / 'Vocab/smiles_vocab.pkl'))
    parser.add_argument('--config', default=str(ROOT / 'config.json'))
    parser.add_argument('--pocket-labels')
    parser.add_argument('--output', default=str(ROOT / 'runs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    parser.add_argument('--split-dir', default=str(ROOT / 'splits'))
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--fold', type=int)
    parser.add_argument('--epochs', type=int, default=100,
                        help='Training epochs per fold (default: 100, end-to-end)')
    parser.add_argument('--early-stopping-patience', type=int, default=0,
                        help='Stop after this many epochs without lower validation MSE; 0 disables')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--scheduler', choices=['constant', 'cosine'], default='cosine',
                        help='Default: cosine, matching DMFF; T_max is the number of epochs in each stage')
    parser.add_argument('--eta-min', type=float, default=1e-5)
    parser.add_argument('--grad-clip', type=float, default=0., help='Gradient norm limit; 0 disables clipping')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=True,
                        help='Enable cuDNN determinism; does not guarantee all PyG kernels are deterministic')
    parser.add_argument('--warmup-epochs', type=int, default=0,
                        help='Optional additional warmup epochs; --epochs counts main-stage epochs')
    parser.add_argument('--warmup-mode', choices=['full_online', 'same'], default='full_online',
                        help='Warmup with all residue gates at 1, or keep the main-stage mode')
    parser.add_argument('--allow-pair-overlap', action='store_true',
                        help='Explicitly allow historical row splits with repeated pairs across subsets')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--threads', type=int, default=2)
    return parser


def main():
    args = build_parser().parse_args()
    if args.epochs < 1 or args.warmup_epochs < 0 or args.grad_clip < 0 or args.threads < 1:
        raise ValueError('Require positive epochs/threads and nonnegative warmup/grad-clip')
    if args.early_stopping_patience < 0:
        raise ValueError('early-stopping-patience must be nonnegative')
    torch.set_num_threads(args.threads)
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    dataset = AffinityDataset(args.csv, args.esm_dir, args.contact_dir, args.vocab,
                              esm_dim=config['esm_dim'], pocket_labels=args.pocket_labels)
    result = train_folds(dataset, config, args.output, args.split_dir, args.folds, args.fold,
                          args.epochs, args.batch_size, args.workers, args.device, args.seed, args.lr,
                          scheduler=args.scheduler, eta_min=args.eta_min, grad_clip=args.grad_clip,
                          deterministic=args.deterministic, warmup_epochs=args.warmup_epochs,
                          warmup_mode=args.warmup_mode, allow_pair_overlap=args.allow_pair_overlap,
                          early_stopping_patience=args.early_stopping_patience)
    print(f"mean_test_mse={result['mean_mse']:.6f}; output={args.output}")


if __name__ == '__main__':
    main()
