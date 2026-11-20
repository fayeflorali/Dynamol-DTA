"""Read-only comparison of actual CSVs, vocabularies, windows and frozen splits."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'DynaMol-DTA'))
from comparison.protocol import split_audit
from dynamol.data import load_vocab, tokenize, load_torch


def audit(csv, split_dir, esm_dir=None):
    csv = Path(csv)
    frame = pd.read_csv(csv)
    baseline = ROOT / 'DMFF-DTA-main1'
    vocab = load_vocab(ROOT / 'DynaMol-DTA/Vocab/smiles_vocab.pkl')
    lengths = [len(tokenize(sm, vocab)) - 2 for sm in frame['compound_iso_smiles'].unique()]
    result = {'rows': len(frame), 'exact_duplicate_rows': int(frame.duplicated().sum()),
              'repeated_pair_rows': int(frame.duplicated(['compound_iso_smiles', 'target_key']).sum()),
              'csv_sha256': hashlib.sha256(csv.read_bytes()).hexdigest(),
              'same_baseline_csv': (baseline / csv.name).exists() and
                  csv.read_bytes() == (baseline / csv.name).read_bytes(),
              'same_smiles_vocab': (ROOT / 'DynaMol-DTA/Vocab/smiles_vocab.pkl').read_bytes() ==
                  (baseline / 'Vocab/smiles_vocab.pkl').read_bytes(),
              'max_smiles_content_tokens': max(lengths),
              'smiles_exceeding_baseline_540_token_cap': sum(n > 540 for n in lengths),
              'max_protein_window': int(frame['target_sequence'].str.len().max()),
              'invalid_windows': int(((frame['target_sequence_end'] - frame['target_sequence_start']) !=
                                      frame['target_sequence'].str.len()).sum()),
              'splits': [],
              'remaining_architecture_differences': ['baseline SOS/length attention masks versus '
                  'DynaMol explicit valid-token masks', 'baseline token-derived atom features versus '
                  'RDKit-order MolUNet atom features', 'ESM representation and online graph updates']}
    if esm_dir is not None:
        metadata_verified = legacy = 0
        for _, row in frame.drop_duplicates('uniprot' if 'uniprot' in frame else 'target_key').iterrows():
            name = str(row['uniprot']) if 'uniprot' in frame else str(row['target_key'])
            value = load_torch(Path(esm_dir) / f'{name}.pt')
            if isinstance(value, dict):
                if value.get('sequence') != row['target_sequence']:
                    raise ValueError(f'ESM metadata differs from CSV: {name}')
                value = value['embedding']
                metadata_verified += 1
            else:
                legacy += 1
            if tuple(value.shape) != (len(row['target_sequence']), 640):
                raise ValueError(f'Invalid ESM shape for {name}')
        result['esm_cache_audit'] = {'sequence_metadata_verified': metadata_verified,
                                     'legacy_without_sequence_metadata': legacy,
                                     'note': 'Legacy tensor shapes cannot establish sequence identity'}
    for p in sorted(Path(split_dir).glob(f'{csv.stem}_pair_fold*.json')):
        payload = json.loads(p.read_text())
        result['splits'].append({'file': str(p), **split_audit(frame, {k: payload[k]
                                            for k in ['train', 'val', 'test']})})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--split-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--esm-dir')
    args = parser.parse_args()
    report = audit(args.csv, args.split_dir, args.esm_dir)
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'splits'}, indent=2))
