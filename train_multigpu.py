"""Schedule independent cross-validation folds across visible CUDA devices."""
from collections import deque
import json
from pathlib import Path
import subprocess
import sys
import time

import torch
from train import ROOT, build_parser


def run_parallel(args, gpus):
    output = Path(args.output).resolve()
    # Never combine old checkpoints or results with a new cross-validation run.
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f'Output directory must be empty: {output}')
    (output / 'run_config.json').write_text(json.dumps(vars(args), indent=2))
    pending = deque(range(args.folds))
    active = {}
    results = {}
    started = time.perf_counter()
    try:
        while pending or active:
            for gpu in gpus:
                if not pending or gpu in active:
                    continue
                fold = pending.popleft()
                fold_dir = output / f'fold{fold}'
                fold_dir.mkdir()
                command = [sys.executable, '-u', str(ROOT / 'train.py')]
                for key in ('csv', 'esm_dir', 'contact_dir', 'vocab', 'config',
                            'pocket_labels', 'split_dir', 'folds', 'epochs',
                            'batch_size', 'workers', 'seed', 'lr', 'threads',
                            'scheduler', 'eta_min', 'grad_clip', 'warmup_epochs', 'warmup_mode',
                            'early_stopping_patience'):
                    value = getattr(args, key, None)
                    if value is not None:
                        command.extend(['--' + key.replace('_', '-'), str(value)])
                command.append('--deterministic' if getattr(args, 'deterministic', True)
                               else '--no-deterministic')
                if getattr(args, 'allow_pair_overlap', False):
                    command.append('--allow-pair-overlap')
                command.extend(['--fold', str(fold), '--device', f'cuda:{gpu}',
                                '--output', str(fold_dir)])
                log = (fold_dir / 'train.log').open('w')
                try:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                except BaseException:
                    log.close()
                    raise
                active[gpu] = (fold, process, log)
                print(f'Start fold={fold} cuda:{gpu} pid={process.pid} log={log.name}', flush=True)
            for gpu, (fold, process, log) in list(active.items()):
                status = process.poll()
                if status is None:
                    continue
                log.close()
                del active[gpu]
                if status:
                    raise RuntimeError(f'Fold {fold} failed (exit {status}); see {log.name}')
                result = json.loads((output / f'fold{fold}' / f'fold{fold}.json').read_text())
                if result['fold'] != fold:
                    raise RuntimeError(f'Unexpected fold result: {fold}')
                results[fold] = result
                print(f'Finished fold={fold} cuda:{gpu} test_mse={result["metrics"]["mse"]:.6f}', flush=True)
            if active:
                time.sleep(1)
    finally:
        # Stop only the child processes launched by this scheduler.
        for _, process, _ in active.values():
            if process.poll() is None:
                process.terminate()
        for _, process, log in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()
    folds = [results[fold] for fold in range(args.folds)]
    summary = {'model': 'DynaMol-DTA', 'folds': folds,
               'mean_mse': sum(item['metrics']['mse'] for item in folds) / len(folds),
               'wall_seconds': time.perf_counter() - started}
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f'Completed {args.folds} folds; mean_test_mse={summary["mean_mse"]:.6f}; output={output}', flush=True)
    return summary


def main():
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(batch_size=128)
    parser.add_argument('--gpus', default='0,1,2,3',
                        help='Comma-separated CUDA indices, relative to CUDA_VISIBLE_DEVICES')
    args = parser.parse_args()
    if args.fold is not None:
        parser.error('Use train.py --fold for a single fold; this launcher runs all folds')
    try:
        gpus = [int(value) for value in args.gpus.split(',')]
    except ValueError:
        parser.error('--gpus must be comma-separated integers')
    if len(set(gpus)) != len(gpus) or any(gpu < 0 or gpu >= torch.cuda.device_count() for gpu in gpus):
        parser.error('--gpus must contain unique, available CUDA device indices')
    if args.folds < 2 or args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.threads < 1:
        parser.error('Require folds >= 2, positive epochs/batch-size/threads, workers >= 0')
    if args.warmup_epochs < 0 or args.grad_clip < 0 or not 0 <= args.eta_min <= args.lr:
        parser.error('Require nonnegative warmup/grad-clip and 0 <= eta-min <= lr')
    run_parallel(args, gpus)


if __name__ == '__main__':
    main()
