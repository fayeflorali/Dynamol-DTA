import random

import numpy as np
import torch


def seed_everything(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    # cuDNN controls do not guarantee bitwise determinism for all PyG kernels.


def regression_metrics(labels, predictions):
    """Float64 MSE, tie-aware CI, and the existing DeepDTA rm2 convention."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if not len(y) or y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Metrics require equally sized, nonempty finite arrays')
    _, ranks = np.unique(p, return_inverse=True)
    tree = np.zeros(len(np.unique(p)) + 1, dtype=np.int64)
    order = np.argsort(y)
    total = pairs = start = 0
    score = 0.

    def prefix(index):
        count = 0
        while index:
            count += int(tree[index])
            index -= index & -index
        return count

    while start < len(order):
        stop = start + 1
        while stop < len(order) and y[order[stop]] == y[order[start]]:
            stop += 1
        for index in order[start:stop]:
            rank = int(ranks[index]) + 1
            less, equal_or_less = prefix(rank - 1), prefix(rank)
            score += less + .5 * (equal_or_less - less)
            pairs += total
        for index in order[start:stop]:
            rank = int(ranks[index]) + 1
            while rank < len(tree):
                tree[rank] += 1
                rank += rank & -rank
        total += stop - start
        start = stop
    rm2 = None
    if len(y) > 1 and np.var(y) > 0 and np.var(p) > 0:
        yc, pc = y - y.mean(), p - p.mean()
        r2 = float(np.sum(yc * pc) ** 2 / (np.sum(yc ** 2) * np.sum(pc ** 2)))
        k = np.sum(y * p) / np.sum(p * p)
        r02 = 1 - np.sum((y - k * p) ** 2) / np.sum(yc ** 2)
        rm2 = float(r2 * (1 - np.sqrt(abs(r2 ** 2 - r02 ** 2))))
    return {'mse': float(np.mean((y - p) ** 2)),
            'ci': float(score / pairs) if pairs else None, 'rm2': rm2}


def split_audit(frame, indices):
    """Audit pair overlap using exact SMILES and target_key; retain all rows."""
    keys = list(zip(frame['compound_iso_smiles'].astype(str), frame['target_key'].astype(str)))
    groups = {name: {keys[int(i)] for i in rows} for name, rows in indices.items()}
    overlap = {a + '_' + b: len(groups[a] & groups[b])
               for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
    return {'repeated_pair_rows': len(keys) - len(set(keys)), 'pair_overlap': overlap,
            'pair_key': ['compound_iso_smiles', 'target_key']}


def require_disjoint_pairs(frame, indices, allow_overlap=False):
    audit = split_audit(frame, indices)
    if any(audit['pair_overlap'].values()) and not allow_overlap:
        raise ValueError('Drug-target pairs cross subsets. Generate shared grouped splits with '
                         'comparison/prepare_splits.py, or explicitly allow legacy pair overlap.')
    return audit


def make_scheduler(optimizer, kind, epochs, eta_min):
    if kind == 'constant':
        return None
    if kind != 'cosine':
        raise ValueError('scheduler must be constant or cosine')
    if not 0 <= eta_min <= min(group['lr'] for group in optimizer.param_groups):
        raise ValueError('eta_min must be between zero and the learning rate')
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
