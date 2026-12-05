import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.prepare_wave_dataset import DEFAULT_INPUT, encode, prepare


LABELS = ['GRAPH', 'KNOW', 'FLOW', 'TEXT', 'NUM', 'COMPUTE', 'MIND', 'NET', 'ACTION']


def source(tmp_path, samples):
    path = tmp_path / 'input.json'
    path.write_text(json.dumps({'name': 'fixture', 'labels': LABELS, 'samples': samples}), encoding='utf-8')
    return path


def rows(path):
    return [json.loads(line) for line in (path / 'samples.jsonl').read_text(encoding='utf-8').splitlines()]


def test_real_corpus_provenance_and_preserved_splits(tmp_path):
    original = json.loads(DEFAULT_INPUT.read_text(encoding='utf-8'))
    metadata = prepare(DEFAULT_INPUT, tmp_path / 'output')
    samples = rows(tmp_path / 'output')
    assert len(samples) == len(original['samples']) == 4950
    assert metadata['source_counts']['synthetic-v1'] == 4500
    assert not metadata['synthetic_generation']
    assert metadata['split_counts'] == {'train': 4770, 'val': 90, 'test': 90}
    assert metadata['schema_version'] == 1
    for row in samples:
        src = original['samples'][row['source_index']]
        assert row['query'] == src['query'] and row['split'] == src['split']
        assert len(row['input']) == 256 and row['target'] == [int(i == src['label']) for i in range(9)]


def test_determinism_group_split_and_fixed_encoding(tmp_path):
    samples = [{'query': 'Alpha', 'label': 0, 'group': 'g', 'source': 's', 'split': 'val'},
               {'query': 'Beta', 'label': 1, 'group': 'g', 'source': 's'},
               {'query': 'Gamma', 'label': 2}]
    path = source(tmp_path, samples)
    prepare(path, tmp_path / 'a')
    prepare(path, tmp_path / 'b')
    assert (tmp_path / 'a' / 'samples.jsonl').read_bytes() == (tmp_path / 'b' / 'samples.jsonl').read_bytes()
    assert rows(tmp_path / 'a')[1]['split'] == 'val'
    assert encode('  Café  ') == encode('café')
    assert len(encode('unseen 🐈')) == 256
    assert sum(encode('unseen 🐈')) == pytest.approx(1)


def test_dedup_and_conflicts(tmp_path):
    sample = {'query': 'Same text', 'label': 0, 'split': 'train'}
    path = source(tmp_path, [sample, dict(sample, query=' SAME   TEXT ')])
    assert prepare(path, tmp_path / 'out')['deduplication']['duplicates_removed'] == 1
    assert len(rows(tmp_path / 'out')) == 1
    for i, change in enumerate([{'label': 1}, {'split': 'test'}, {'source': 'other'}]):
        path = source(tmp_path, [sample, dict(sample, **change)])
        with pytest.raises(ValueError, match='conflicting duplicate'):
            prepare(path, tmp_path / f'bad{i}')
    path = source(tmp_path, [dict(sample, group='g'), {'query': 'other', 'label': 1, 'group': 'g', 'split': 'test'}])
    with pytest.raises(ValueError, match='conflicting splits'):
        prepare(path, tmp_path / 'bad-group')


def test_windows_only_explicit_groups_and_last_existing_label(tmp_path):
    path = source(tmp_path, [
        {'query': 'one', 'label': 0, 'source': 's', 'group': 'g', 'split': 'train'},
        {'query': 'outside', 'label': 3, 'split': 'test'},
        {'query': 'two', 'label': 1, 'source': 's', 'group': 'g', 'split': 'train'},
        {'query': 'three', 'label': 2, 'source': 'other', 'group': 'g', 'split': 'test'},
    ])
    prepare(path, tmp_path / 'out', window_size=2)
    result = rows(tmp_path / 'out')
    assert len(result) == 1
    assert result[0]['source_indices'] == [0, 2]
    assert result[0]['split'] == 'train' and result[0]['target'] == [0, 1, 0, 0, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match='unsupported context'):
        prepare(path, tmp_path / 'bad', target='context')


def test_cli_and_overwrite_protection(tmp_path):
    path = source(tmp_path, [{'query': 'x', 'label': 0}])
    command = [sys.executable, 'tools/prepare_wave_dataset.py', '--input', str(path), '--output-dir', str(tmp_path / 'out')]
    result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True)
    assert result.returncode == 0 and 'Prepared 1 samples' in result.stdout
    with pytest.raises(FileExistsError):
        prepare(path, tmp_path / 'out')
