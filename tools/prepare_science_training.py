#!/usr/bin/env python3
"""Prepare sparse document features and train-only weak metadata topic labels.

Usage: python tools/prepare_science_training.py INPUT.jsonl OUTPUT_DIR

Only explicitly recognized permissive record licenses are accepted; a record
license does not establish rights to its title or abstract. Text-derived features
require --text-rights-verified, an assertion by the operator, not legal advice.
Held-out documents have no labels: external evaluation labels must be obtained
separately. Duplicate IDs with differing records fail; exact normalized text
(title plus abstract) is deduplicated deterministically by smallest ID.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

LICENSES = frozenset({'cc0-1.0', 'cc-by-4.0', 'cc-by-3.0', 'cc-by-sa-4.0', 'cc-by-sa-3.0', 'public-domain'})
MAX_LINE_BYTES = 2_000_000
MAX_DOCUMENTS = 100_000


def normalized_text(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def split_for(doc_id, seed):
    key = json.dumps([seed, doc_id], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % 10000
    return 'train' if bucket < 8000 else 'val' if bucket < 9000 else 'test'


def validate(raw):
    if not isinstance(raw, dict):
        raise ValueError('document must be an object')
    for key in ('id', 'source', 'license'):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError(f'{key} must be a nonempty string')
    for key in ('title', 'abstract'):
        if not isinstance(raw.get(key), str):
            raise ValueError(f'{key} must be a string')
    if not isinstance(raw.get('topics'), list) or any(not isinstance(t, str) or not t.strip() for t in raw['topics']):
        raise ValueError('topics must be a list of nonempty strings')
    year = raw.get('year')
    if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
        raise ValueError('year must be an integer or null')
    return {**raw, 'id': raw['id'].strip(), 'source': raw['source'].strip(),
            'license': raw['license'].strip().lower()}


def features(doc, text_rights_verified):
    result = ['source=' + doc['source']]
    if doc.get('year') is not None:
        result.append('year=' + str(doc['year']))
    if text_rights_verified:
        text = normalized_text(doc['title'] + ' ' + doc['abstract'])
        result.extend('text=' + token for token in re.findall(r'[^\W_]+', text, flags=re.UNICODE))
    return Counter(result)


def prepare(input_path, output_dir, *, seed='0', text_rights_verified=False):
    input_path, output_dir = Path(input_path), Path(output_dir)
    names = ('samples.jsonl', 'metadata.json')
    if any((output_dir / name).resolve() == input_path.resolve() for name in names):
        raise ValueError('input must not be an output file')
    docs = {}
    input_hash = hashlib.sha256()
    duplicate_ids = 0
    with input_path.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            input_hash.update(line)
            if number > MAX_DOCUMENTS * 10 or len(line) > MAX_LINE_BYTES:
                raise ValueError(f'line {number}: input limit exceeded')
            try:
                doc = validate(json.loads(line))
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValueError(f'line {number}: {exc}') from exc
            if doc['id'] in docs:
                if docs[doc['id']] != doc:
                    raise ValueError(f"line {number}: conflicting duplicate id {doc['id']!r}")
                duplicate_ids += 1
            else:
                docs[doc['id']] = doc
            if len(docs) > MAX_DOCUMENTS:
                raise ValueError('document limit exceeded')

    rejected = Counter()
    accepted = []
    for doc in sorted(docs.values(), key=lambda d: d['id']):
        if doc['license'] not in LICENSES:
            rejected[doc['license']] += 1
        else:
            accepted.append(doc)
    seen_text = {}
    unique = []
    text_duplicates = []
    for doc in accepted:
        text_key = (normalized_text(doc['title']), normalized_text(doc['abstract']))
        if any(text_key) and text_key in seen_text:
            text_duplicates.append({'id': doc['id'], 'kept_id': seen_text[text_key]})
            continue
        if any(text_key):
            seen_text[text_key] = doc['id']
        unique.append(doc)

    splits = {d['id']: split_for(d['id'], seed) for d in unique}
    vocab = sorted({f for d in unique if splits[d['id']] == 'train'
                    for f in features(d, text_rights_verified)})
    indices = {feature: i for i, feature in enumerate(vocab)}
    samples = []
    for doc in unique:
        split = splits[doc['id']]
        counts = features(doc, text_rights_verified)
        sparse = sorted([[indices[f], count] for f, count in counts.items() if f in indices])
        sample = {'id': doc['id'], 'split': split, 'features': sparse,
                  'provenance': {'source': doc['source'], 'license': doc['license'],
                                 'metadata_license': doc.get('metadata_license'),
                                 'license_uncertainty': doc.get('license_uncertainty'),
                                 'retrieved_at': doc.get('retrieved_at'),
                                 'upstream': doc.get('provenance')}}
        if split == 'train':
            sample['weak_topics'] = sorted(set(t.strip() for t in doc['topics']))
        samples.append(sample)
    metadata = {'format': 'science-sparse-v1', 'input_sha256': input_hash.hexdigest(),
                'seed': seed, 'split_method': 'sha256-json-seed-id-80-10-10',
                'feature_vocabulary': vocab, 'feature_values': 'token or metadata occurrence counts',
                'vocabulary_fit': 'train only', 'text_rights_verified': text_rights_verified,
                'license_policy': {'allowed_exact': sorted(LICENSES), 'rejected_counts': dict(sorted(rejected.items())),
                                   'notice': 'Record license does not establish rights to title or abstract.'},
                'label_policy': 'weak source metadata topics, train only; not human-verified evaluation labels',
                'deduplication': {'duplicate_ids': duplicate_ids, 'duplicate_text': text_duplicates,
                                  'text_normalization': 'NFKC, casefold, whitespace collapse; title and abstract separately; empty excluded'},
                'split_counts': dict(sorted(Counter(s['split'] for s in samples).items()))}
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / names[0]).open('w', encoding='utf-8', newline='\n') as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n')
    (output_dir / names[1]).write_text(json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n', encoding='utf-8')
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--seed', default='0')
    parser.add_argument('--text-rights-verified', action='store_true', help='assert rights to use title and abstract for text-derived features')
    args = parser.parse_args(argv)
    try:
        result = prepare(args.input, args.output_dir, seed=args.seed, text_rights_verified=args.text_rights_verified)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result['split_counts'], sort_keys=True))


if __name__ == '__main__':
    main()
