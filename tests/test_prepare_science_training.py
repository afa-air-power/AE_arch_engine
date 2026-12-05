import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.prepare_science_training import prepare, normalized_text, split_for


class PrepareScienceTrainingTests(unittest.TestCase):
    def record(self, ident, title='A paper', abstract='An abstract', license='cc-by-4.0', topics=None):
        return {'id': ident, 'title': title, 'abstract': abstract, 'topics': topics or ['physics'],
                'references': [], 'source': 'fixture', 'license': license,
                'metadata_license': 'CC0-1.0', 'license_uncertainty': 'verify separately',
                'retrieved_at': '2026-01-01T00:00:00Z', 'provenance': {'fixture': True}}

    def write_input(self, directory, records):
        path = directory / 'input.jsonl'
        with path.open('w', encoding='utf-8') as stream:
            for record in records:
                stream.write(json.dumps(record) + '\n')
        return path

    def test_metadata_only_by_default_and_train_vocab(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            records = [self.record('a', 'Alpha', 'first', topics=['one']),
                       self.record('b', 'Beta', 'second', topics=['two'])]
            source = self.write_input(root, records)
            prepare(source, root / 'out', seed='test')
            samples = [json.loads(line) for line in (root / 'out' / 'samples.jsonl').read_text().splitlines()]
            metadata = json.loads((root / 'out' / 'metadata.json').read_text())
            self.assertFalse(any(f[0] >= len(metadata['feature_vocabulary']) for s in samples for f in s['features']))
            self.assertNotIn('text=alpha', metadata['feature_vocabulary'])
            self.assertEqual(metadata['vocabulary_fit'], 'train only')
            self.assertTrue(all('weak_topics' in s for s in samples if s['split'] == 'train'))
            self.assertTrue(all('weak_topics' not in s for s in samples if s['split'] != 'train'))

    def test_text_requires_explicit_rights_assertion(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = self.write_input(root, [self.record('a', 'DistinctiveToken', '')])
            prepare(source, root / 'no-text')
            prepare(source, root / 'with-text', text_rights_verified=True)
            no_text = json.loads((root / 'no-text' / 'metadata.json').read_text())
            with_text = json.loads((root / 'with-text' / 'metadata.json').read_text())
            self.assertFalse(no_text['text_rights_verified'])
            self.assertTrue(with_text['text_rights_verified'])
            self.assertIn('text=distinctivetoken', with_text['feature_vocabulary'])

    def test_license_is_checked_and_reported(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = self.write_input(root, [self.record('ok'), self.record('bad', license='unknown')])
            metadata = prepare(source, root / 'out')
            self.assertEqual(metadata['license_policy']['rejected_counts'], {'unknown': 1})
            samples = (root / 'out' / 'samples.jsonl').read_text().splitlines()
            self.assertEqual(len(samples), 1)

    def test_conflicting_id_fails_and_exact_normalized_text_deduplicates(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = self.write_input(root, [self.record('z', ' Same  title ', 'body'),
                                             self.record('a', 'same title', ' BODY '),
                                             self.record('x', 'x', 'x')])
            metadata = prepare(source, root / 'out')
            self.assertEqual(metadata['deduplication']['duplicate_text'], [{'id': 'z', 'kept_id': 'a'}])
            ids = [json.loads(line)['id'] for line in (root / 'out' / 'samples.jsonl').read_text().splitlines()]
            self.assertNotIn('z', ids)
            conflict = self.write_input(root, [self.record('same', title='one'), self.record('same', title='two')])
            with self.assertRaisesRegex(ValueError, 'conflicting duplicate id'):
                prepare(conflict, root / 'bad')

    def test_normalization_and_split_are_reproducible(self):
        self.assertEqual(normalized_text('  Café\n  TEST '), 'café test')
        self.assertEqual(split_for('id', 'seed'), split_for('id', 'seed'))


if __name__ == '__main__':
    unittest.main()
