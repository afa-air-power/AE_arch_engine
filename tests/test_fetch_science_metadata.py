import json
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.fetch_science_metadata import (abstract_from_index, normalize_arxiv,
                                          normalize_openalex, parse_page, collect)


class FetchMetadataTests(unittest.TestCase):
    def test_openalex_inverted_index_and_incomplete_data(self):
        item = {'id': 'https://openalex.org/W1', 'title': ' T ',
                'abstract_inverted_index': {'hello': [1], 'world': [0, 'bad']},
                'authorships': [{'author': {'display_name': 'A'}}, {}],
                'topics': [{'display_name': 'Physics'}, {}], 'referenced_works': ['W2', 4],
                'publication_year': 2020}
        record = normalize_openalex(item, 'now')
        self.assertEqual(record['abstract'], 'world hello')
        self.assertEqual(record['authors'], ['A'])
        self.assertEqual(record['references'], ['W2'])
        self.assertEqual(record['license'], 'unknown')
        self.assertEqual(record['metadata_license'], 'CC0-1.0 (OpenAlex data)')
        self.assertIsNone(normalize_openalex({}, 'now'))

    def test_malformed_openalex_response(self):
        with self.assertRaises(ValueError):
            parse_page('openalex', b'{"results": "bad"}', 'now')
        self.assertEqual(abstract_from_index(None), None)

    def test_arxiv_xml_normalization(self):
        xml = '''<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry><id>http://arxiv.org/abs/1</id><title> Title </title><summary> Abstract </summary>
          <published>2023-01-01T00:00:00Z</published><author><name>A</name></author>
          <category term="cs.AI"/><arxiv:license>http://creativecommons.org/licenses/by/4.0/</arxiv:license></entry></feed>'''
        records, cursor, count = parse_page('arxiv', xml.encode(), 'now')
        self.assertEqual(count, 1)
        self.assertEqual(records[0]['year'], 2023)
        self.assertEqual(records[0]['authors'], ['A'])
        self.assertEqual(records[0]['topics'], ['cs.AI'])
        self.assertEqual(records[0]['license_uncertainty'][:6], 'Record')

    def test_malformed_arxiv_xml(self):
        with self.assertRaises(ET.ParseError):
            parse_page('arxiv', b'<not-xml', 'now')

    def test_fixture_pagination_and_deduplication(self):
        fixture = Path(self.id().split('.')[0] + '-fixture.json')
        try:
            fixture.write_text(json.dumps({'results': [
                {'id': 'W1', 'title': 'one'}, {'id': 'W1', 'title': 'duplicate'}]}))
            with patch('tools.fetch_science_metadata.fetch') as network:
                records = collect('openalex', '', 2, fixture=fixture)
            network.assert_not_called()
            self.assertEqual([x['id'] for x in records], ['W1'])
        finally:
            fixture.unlink(missing_ok=True)

    def test_no_network_without_opt_in(self):
        with self.assertRaises(ValueError):
            collect('openalex', 'x', 1)


if __name__ == '__main__':
    unittest.main()
