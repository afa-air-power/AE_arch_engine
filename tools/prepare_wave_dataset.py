#!/usr/bin/env python3
"""Prepare a labelled wave dataset without fitting features on the corpus.

Writes samples.jsonl and metadata.json. Sequence windows require an explicit
sample group; source/cluster alone do not imply a meaningful sequence. The
last sample's existing class label is the target of each window.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / 'training/corpora/text_clusters_expanded.json'
SPLITS = ('train', 'val', 'test')
SCHEMA_VERSION = 1


def normalized_text(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def split_for(group, seed='wave-v1'):
    digest = hashlib.sha256(json.dumps([seed, group], ensure_ascii=False, separators=(',', ':')).encode()).digest()
    value = int.from_bytes(digest[:8], 'big') / 2**64
    return 'train' if value < 0.8 else 'val' if value < 0.9 else 'test'


def encode(query):
    """Normalized UTF-8 byte frequencies, with a fixed 256-byte vocabulary."""
    data = normalized_text(query).encode('utf-8')
    counts = [0] * 256
    for byte in data:
        counts[byte] += 1
    return [count / len(data) for count in counts]


def prepare(input_path, output_dir, *, seed='wave-v1', window_size=1, target='class'):
    if target != 'class':
        raise ValueError('unsupported context target; only class targets are available')
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
        raise ValueError('window_size must be a positive integer')
    input_path, output_dir = Path(input_path), Path(output_dir)
    raw = input_path.read_bytes()
    corpus = json.loads(raw)
    labels = corpus.get('labels')
    if not isinstance(labels, list) or len(labels) != 9 or any(not isinstance(x, str) or not x for x in labels) or len(set(labels)) != 9:
        raise ValueError('corpus must declare nine distinct labels')
    if not isinstance(corpus.get('samples'), list):
        raise ValueError('samples must be a list')

    groups, seen, records = defaultdict(list), {}, []
    duplicates = 0
    for index, sample in enumerate(corpus['samples']):
        if not isinstance(sample, dict):
            raise ValueError(f'sample {index}: expected object')
        query, label = sample.get('query'), sample.get('label')
        if not isinstance(query, str) or not normalized_text(query):
            raise ValueError(f'sample {index}: invalid query')
        if type(label) is not int or not 0 <= label < 9:
            raise ValueError(f'sample {index}: invalid label')
        if 'cluster' in sample and sample['cluster'] != labels[label]:
            raise ValueError(f'sample {index}: cluster conflicts with label')
        split = sample.get('split')
        if split is not None and split not in SPLITS:
            raise ValueError(f'sample {index}: invalid split')
        source = sample.get('source')
        group = sample.get('group')
        if source is not None and (not isinstance(source, str) or not source):
            raise ValueError(f'sample {index}: invalid source')
        if group is not None and (not isinstance(group, str) or not group):
            raise ValueError(f'sample {index}: invalid group')
        key = normalized_text(query)
        group_key = ('group', source, group) if group is not None else ('query', key)
        record = {'query': query, 'label': label, 'source': source, 'group': group,
                  'split': split, 'source_index': index, '_key': group_key}
        if key in seen:
            previous = seen[key]
            if (previous['label'] != label or previous['_key'] != group_key or
                    previous['source'] != source or
                    (previous['split'] is not None and split is not None and previous['split'] != split)):
                raise ValueError(f'sample {index}: conflicting duplicate query')
            if previous['split'] is None:
                previous['split'] = split
            duplicates += 1
            continue
        seen[key] = record
        records.append(record)
        groups[group_key].append(record)

    for key, members in groups.items():
        specified = {r['split'] for r in members if r['split'] is not None}
        if len(specified) > 1:
            raise ValueError(f'group has conflicting splits: {key!r}')
        split = next(iter(specified)) if specified else split_for(key, seed)
        for record in members:
            record['split'] = split

    def item(record):
        return {'query': record['query'], 'input': encode(record['query']),
                'label': record['label'], 'source': record['source'],
                'group': record['group'], 'source_index': record['source_index']}

    output = []
    if window_size == 1:
        for record in records:
            row = item(record)
            row.update(split=record['split'], target=[int(i == record['label']) for i in range(9)])
            output.append(row)
    else:
        for members in groups.values():
            if members[0]['group'] is None:
                continue
            for start in range(len(members) - window_size + 1):
                window = members[start:start + window_size]
                last = window[-1]
                output.append({'split': last['split'], 'inputs': [encode(r['query']) for r in window],
                               'target': [int(i == last['label']) for i in range(9)],
                               'label': last['label'], 'source': last['source'], 'group': last['group'],
                               'source_indices': [r['source_index'] for r in window],
                               'queries': [r['query'] for r in window]})

    metadata = {'schema_version': SCHEMA_VERSION, 'source': {'path': str(input_path),
                'sha256': hashlib.sha256(raw).hexdigest(), 'name': corpus.get('name')},
                'labels': labels, 'target': 'one_hot_class', 'target_dimension': 9,
                'encoding': {'type': 'normalized_utf8_byte_frequency', 'dimension': 256,
                             'normalization': 'NFKC, casefold, collapse whitespace', 'fit': 'none'},
                'split_policy': {'existing': 'preserved', 'missing': 'sha256 group, 80/10/10', 'seed': seed},
                'group_policy': 'explicit (source, group); otherwise normalized query',
                'sequence': {'window_size': window_size, 'order': 'corpus order',
                             'target': 'last class', 'requires_explicit_group': True},
                'deduplication': {'key': 'normalized query', 'duplicates_removed': duplicates},
                'input_samples': len(corpus['samples']), 'unique_samples': len(records),
                'output_samples': len(output),
                'split_counts': {s: sum(row['split'] == s for row in output) for s in SPLITS},
                'source_counts': dict(sorted(Counter(r['source'] or '<unspecified>' for r in records).items())),
                'synthetic_generation': False}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ('samples.jsonl', 'metadata.json'):
        if (output_dir / name).exists() or (output_dir / name).resolve() == input_path.resolve():
            raise FileExistsError(f'refusing to overwrite {output_dir / name}')
    with (output_dir / 'samples.jsonl').open('x', encoding='utf-8') as stream:
        for row in output:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', default='wave-v1')
    parser.add_argument('--window-size', type=int, default=1)
    parser.add_argument('--target', default='class', help='only class is supported; context targets are unavailable')
    args = parser.parse_args()
    try:
        result = prepare(args.input, args.output_dir, seed=args.seed, window_size=args.window_size, target=args.target)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Prepared {result['output_samples']} samples; splits: {result['split_counts']}; "
          f"duplicates removed: {result['deduplication']['duplicates_removed']}")
    print(f"Source counts: {result['source_counts']} (no synthetic samples generated)")
    print(f"Output: {args.output_dir}")


if __name__ == '__main__':
    main()
