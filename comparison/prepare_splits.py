"""Create new pair-grouped splits shared by both models, without changing CSVs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison.protocol import require_disjoint_pairs


def prepare(csv, output, folds=5, seed=0):
    csv, output = Path(csv).resolve(), Path(output).resolve()
    frame = pd.read_csv(csv)
    keys = list(zip(frame['compound_iso_smiles'].astype(str), frame['target_key'].astype(str)))
    unique = sorted(set(keys))
    if len(unique) < max(10, folds):
        raise ValueError('Need at least max(10, folds) distinct pairs')
    lookup = {key: i for i, key in enumerate(unique)}
    row_groups = np.array([lookup[key] for key in keys])
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty split directory; historical splits are preserved')
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for fold, (outer, test) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(unique)):
        train, val = train_test_split(outer, test_size=.1 / (1 - 1 / folds), random_state=seed)
        indices = {name: np.flatnonzero(np.isin(row_groups, groups)).tolist()
                   for name, groups in [('train', train), ('val', val), ('test', test)]}
        audit = require_disjoint_pairs(frame, indices)
        payload = {'dataset': csv.stem, 'split_mode': 'pair', 'pair_grouped': True,
                   'fold': fold, 'n_folds': folds, 'n_rows': len(frame), 'csv_path': str(csv),
                   'csv_md5': hashlib.md5(csv.read_bytes()).hexdigest(), 'split_seed': seed,
                   'recipe': 'KFold over unique exact SMILES/target_key pairs; validation '
                             'split over remaining pairs; all repeated rows retained', **indices}
        (output / f'{csv.stem}_pair_fold{fold}.json').write_text(json.dumps(payload) + '\n')
        reports.append({'fold': fold, 'sizes': {k: len(v) for k, v in indices.items()}, **audit})
    (output / 'audit.json').write_text(json.dumps(reports, indent=2) + '\n')
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(prepare(args.csv, args.output, args.folds, args.seed), indent=2))
