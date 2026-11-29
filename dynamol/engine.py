import json
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import collate, to_device, load_torch
from .model import DynaMolDTA, pocket_loss
from .molunet.utils import get_deg_from_list
from . import frozen_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from comparison.protocol import seed_everything, regression_metrics, make_scheduler, require_disjoint_pairs


def run_epoch(model, loader, device, optimizer=None, grad_clip=0.):
    model.train(optimizer is not None)
    label_batches, prediction_batches = [], []
    loss_sum = None
    sample_count = 0
    pocket_weight = model.config['pocket_loss_weight']
    for batch in loader:
        batch = to_device(batch, device)
        with torch.set_grad_enabled(optimizer is not None):
            prediction, auxiliary = model(batch, return_auxiliary=True)
            loss = torch.nn.functional.mse_loss(prediction, batch['y'])
            if pocket_weight:
                loss = loss + pocket_weight * pocket_loss(batch, auxiliary)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training/evaluation loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                optimizer.step()
        label_batches.append(batch['y'].detach())
        prediction_batches.append(prediction.detach())
        batch_count = len(prediction)
        weighted_loss = loss.detach() * batch_count
        loss_sum = weighted_loss if loss_sum is None else loss_sum + weighted_loss
        sample_count += batch_count
    if not sample_count:
        raise ValueError('Empty data loader')
    labels = torch.cat(label_batches).cpu().tolist()
    predictions = torch.cat(prediction_batches).cpu().tolist()
    result = regression_metrics(labels, predictions)
    result['loss'] = float((loss_sum / sample_count).cpu())
    return result, labels, predictions


def loader_for(dataset, indices, batch_size, workers, training=False, seed=0):
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=training,
                      num_workers=workers, persistent_workers=workers > 0, collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))


def restore_model(path, device='cpu'):
    checkpoint = load_torch(path)
    if checkpoint.get('format_version') != 1 or checkpoint.get('model_name') != 'DynaMol-DTA':
        raise ValueError('Expected a DynaMol-DTA checkpoint; source-model checkpoints are not interchangeable')
    model = DynaMolDTA(checkpoint['config'], checkpoint['deg'], checkpoint['vocab_size']).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    return model, checkpoint


def train_folds(dataset, config, output_dir, split_dir, folds=5, fold=None,
                epochs=100, batch_size=128, workers=0, device='cpu', seed=0, lr=1e-3,
                scheduler='cosine', eta_min=1e-5, grad_clip=0., deterministic=True,
                warmup_epochs=0, warmup_mode='full_online', allow_pair_overlap=False,
                early_stopping_patience=0):
    if early_stopping_patience < 0:
        raise ValueError('early_stopping_patience must be nonnegative')
    if warmup_epochs < 0 or grad_clip < 0:
        raise ValueError('warmup_epochs and grad_clip must be nonnegative')
    if warmup_mode not in ('full_online', 'same'):
        raise ValueError('warmup_mode must be full_online or same')
    if scheduler not in ('constant', 'cosine') or not 0 <= eta_min <= lr:
        raise ValueError('Invalid scheduler or eta_min')
    if epochs < 1 or batch_size < 1 or workers < 0 or folds < 2:
        raise ValueError('epochs/batch-size must be positive; workers >= 0; folds >= 2')
    if len(dataset) < max(10, folds) or (fold is not None and not 0 <= fold < folds):
        raise ValueError('Need >=10 rows for the fixed 10% validation split and a valid fold index')
    if config['pocket_loss_weight'] < 0:
        raise ValueError('pocket_loss_weight must be nonnegative')
    if config['pocket_loss_weight'] > 0 and not dataset.labels:
        raise ValueError('Positive pocket loss weight requires annotated targets')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(p.name != 'train.log' for p in output_dir.iterdir()):
        raise ValueError(f'Output directory must be empty: {output_dir}')
    protocol = dict(epochs=epochs, warmup_epochs=warmup_epochs, warmup_mode=warmup_mode,
                    scheduler=scheduler, eta_min=eta_min, grad_clip=grad_clip, deterministic=deterministic,
                    batch_size=batch_size, lr=lr, seed=seed, allow_pair_overlap=allow_pair_overlap,
                    early_stopping_patience=early_stopping_patience,
                    phase_transition="restore_best_validation_checkpoint_and_reset_optimizer",
                    checkpoint_selection="validation_mse", metric_version="shared_float64_v1", torch_version=torch.__version__,
                    cuda_version=torch.version.cuda, source_root=str(Path(__file__).resolve().parents[1]))
    (output_dir / 'training_protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    frozen_split.SPLIT_DIR = str(Path(split_dir).resolve())
    results = []
    for fold_id in ([fold] if fold is not None else range(folds)):
        seed_everything(seed + fold_id, deterministic)
        indices = frozen_split.load_or_create_fold_split(
            dataset, fold_id, folds, 'pair', str(dataset.csv))
        if any(len(values) == 0 for values in indices.values()):
            raise ValueError('All train/validation/test subsets must be nonempty')
        audit = require_disjoint_pairs(dataset.frame, indices, allow_pair_overlap)
        (output_dir / f'fold{fold_id}_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
        train_smiles = dataset.frame.iloc[indices['train']]['compound_iso_smiles'].unique()
        deg = get_deg_from_list([dataset.drugs[sm] for sm in train_smiles])
        vocab_size = max(46, max(dataset.vocab.stoi.values()) + 1)
        model = DynaMolDTA(config, deg, vocab_size).to(device)
        loaders = {key: loader_for(dataset, value, batch_size, workers, key == 'train', seed + fold_id)
                   for key, value in indices.items()}
        checkpoint_path = output_dir / f'fold{fold_id}.pt'
        history = []
        stage_results = []
        stages = ([('warmup', warmup_epochs)] if warmup_epochs else []) + [('main', epochs)]
        for stage, stage_epochs in stages:
            stage_config = copy.deepcopy(config)
            if stage == 'warmup' and warmup_mode == 'full_online':
                stage_config.update(pocket_mode='full_online', pocket_loss_weight=0.)
            model.config = stage_config
            model.mode = stage_config['pocket_mode']
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            schedule = make_scheduler(optimizer, scheduler, stage_epochs, eta_min)
            stage_checkpoint = (output_dir / f'fold{fold_id}_warmup.pt'
                                if stage == 'warmup' else checkpoint_path)
            best = float('inf')
            best_epoch = 0
            stale_epochs = 0
            for epoch in range(1, stage_epochs + 1):
                if torch.device(device).type == 'cuda':
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                current_lr = optimizer.param_groups[0]['lr']
                train_metrics, _, _ = run_epoch(model, loaders['train'], device, optimizer, grad_clip)
                train_seconds = time.perf_counter() - started
                valid_metrics, _, _ = run_epoch(model, loaders['val'], device)
                epoch_seconds = time.perf_counter() - started
                history.append({'epoch': epoch, 'stage': stage, 'lr': current_lr,
                                'train': train_metrics, 'val': valid_metrics,
                                'train_seconds': train_seconds, 'epoch_seconds': epoch_seconds})
                print(f"fold={fold_id} stage={stage} epoch={epoch}/{stage_epochs} "
                      f"lr={current_lr:.8g} train_mse={train_metrics['mse']:.6f} "
                      f"val_mse={valid_metrics['mse']:.6f}", flush=True)
                if valid_metrics['mse'] < best:
                    best = valid_metrics['mse']
                    best_epoch = epoch
                    stale_epochs = 0
                    torch.save({'format_version': 1, 'model_name': 'DynaMol-DTA',
                                'config': stage_config,
                                'state_dict': {key: value.detach().cpu().clone()
                                               for key, value in model.state_dict().items()},
                                'deg': deg.cpu(), 'vocab_size': vocab_size,
                                'data_manifest': dataset.manifest, 'fold': fold_id,
                                'splits': {key: value.tolist() for key, value in indices.items()},
                                'seed': seed + fold_id, 'epoch': epoch, 'stage': stage,
                                'training_protocol': protocol, 'validation': valid_metrics}, stage_checkpoint)
                else:
                    stale_epochs += 1
                if schedule is not None:
                    schedule.step()
                if early_stopping_patience and stale_epochs >= early_stopping_patience:
                    print(f'early_stop fold={fold_id} stage={stage} epoch={epoch} '
                          f'patience={early_stopping_patience} best_epoch={best_epoch} '
                          f'best_val_mse={best:.6f}', flush=True)
                    break
            stage_results.append(dict(stage=stage, epochs_completed=epoch,
                                      best_epoch=best_epoch, best_val_mse=best,
                                      stopped_early=epoch < stage_epochs))
            # Carry the best validation weights into the next stage, not the last epoch.
            model, _ = restore_model(stage_checkpoint, device)
        # Test only the checkpoint selected by validation MSE.
        model, _ = restore_model(checkpoint_path, device)
        metrics, labels, predictions = run_epoch(model, loaders['test'], device)
        result = {'fold': fold_id, 'metrics': metrics, 'test_indices': indices['test'].tolist(),
                  'labels': labels, 'predictions': predictions, 'history': history,
                  'stages': stage_results}
        (output_dir / f'fold{fold_id}.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        results.append(result)
        del loaders
    summary = {'model': 'DynaMol-DTA', 'folds': results,
               'mean_mse': float(np.mean([item['metrics']['mse'] for item in results]))}
    (output_dir / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
