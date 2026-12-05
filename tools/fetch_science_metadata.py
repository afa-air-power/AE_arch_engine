#!/usr/bin/env python3
"""Fetch OpenAlex or arXiv metadata as JSONL; never downloads PDFs.

Examples:
  python tools/fetch_science_metadata.py --source arxiv --query 'quantum computing' --limit 20 --allow-network --output works.jsonl
  python tools/fetch_science_metadata.py --source openalex --fixture response.json --output works.jsonl

Fixtures are one response file, or a directory containing ordered *.json (OpenAlex)
/ *.xml (arXiv) pages. Cached responses are keyed by URL. Network is disabled
unless --allow-network is explicitly supplied; a cache hit needs no opt-in.
Up to 1000 records are accepted per run, in pages of at most 100. API results
may change, be incomplete, or contain duplicates; no retries are performed.
Metadata licenses do not establish rights to abstracts or other content.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

USER_AGENT = 'ScienceMetadataFetcher/1.0 (metadata research; stdlib Python)'
MAX_LIMIT = 1000
PAGE_SIZE = 100
ATOM = '{http://www.w3.org/2005/Atom}'
ARXIV = '{http://arxiv.org/schemas/atom}'


def text(value):
    return value.strip() if isinstance(value, str) else None


def abstract_from_index(index):
    if not isinstance(index, dict):
        return None
    words = {}
    for word, positions in index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and not isinstance(pos, bool) and 0 <= pos < 100000:
                words.setdefault(pos, word)
    return ' '.join(words[p] for p in sorted(words)) or None


def normalize_openalex(work, retrieved_at):
    if not isinstance(work, dict) or not text(work.get('id')):
        return None
    authors = []
    authorships = work.get('authorships')
    for item in authorships if isinstance(authorships, list) else []:
        if isinstance(item, dict) and isinstance(item.get('author'), dict):
            name = text(item['author'].get('display_name'))
            if name:
                authors.append(name)
    topics = []
    raw_topics = work.get('topics')
    for item in raw_topics if isinstance(raw_topics, list) else []:
        if isinstance(item, dict) and text(item.get('display_name')):
            topics.append(text(item['display_name']))
    refs = work.get('referenced_works')
    location = work.get('best_oa_location') or {}
    license_id = location.get('license') if isinstance(location, dict) else None
    year = work.get('publication_year')
    return {'id': text(work['id']), 'title': text(work.get('title')) or '', 'abstract': abstract_from_index(work.get('abstract_inverted_index')) or '',
            'year': year if isinstance(year, int) and not isinstance(year, bool) else None,
            'references': [r for r in refs if isinstance(r, str)] if isinstance(refs, list) else [],
            'topics': topics, 'authors': authors, 'source': 'openalex',
            'license': text(license_id) or 'unknown',
            'metadata_license': 'CC0-1.0 (OpenAlex data)',
            'license_uncertainty': 'OpenAlex data license does not establish rights to abstracts or other third-party content.',
            'retrieved_at': retrieved_at, 'provenance': {'api': 'https://api.openalex.org/works', 'record_id': text(work['id'])}}


def normalize_arxiv(entry, retrieved_at):
    record_id = text(entry.findtext(ATOM + 'id'))
    if not record_id:
        return None
    published = text(entry.findtext(ATOM + 'published')) or ''
    try:
        year = int(published[:4])
    except ValueError:
        year = None
    license_url = text(entry.findtext(ARXIV + 'license'))
    return {'id': record_id, 'title': text(entry.findtext(ATOM + 'title')) or '',
            'abstract': text(entry.findtext(ATOM + 'summary')) or '', 'year': year,
            'references': [], 'topics': [v for e in entry.findall(ATOM + 'category') if (v := text(e.get('term')))],
            'authors': [v for e in entry.findall(ATOM + 'author') if (v := text(e.findtext(ATOM + 'name')))],
            'source': 'arxiv', 'license': license_url or 'unknown',
            'license_uncertainty': 'Record license, if present, is not a determination of rights to metadata or abstract; verify separately.',
            'retrieved_at': retrieved_at, 'provenance': {'api': 'https://export.arxiv.org/api/query', 'record_id': record_id}}


def parse_page(source, data, retrieved_at):
    if source == 'openalex':
        payload = json.loads(data)
        if not isinstance(payload, dict) or not isinstance(payload.get('results'), list):
            raise ValueError('OpenAlex response must contain a results array')
        records = [normalize_openalex(x, retrieved_at) for x in payload['results']]
        meta = payload.get('meta')
        cursor = meta.get('next_cursor') if isinstance(meta, dict) else None
        return [r for r in records if r], cursor if isinstance(cursor, str) and cursor else None, len(payload['results'])
    root = ET.fromstring(data)
    if root.tag != ATOM + 'feed':
        raise ValueError('arXiv response must be an Atom feed')
    entries = root.findall(ATOM + 'entry')
    records = [normalize_arxiv(x, retrieved_at) for x in entries]
    return [r for r in records if r], None, len(entries)


def make_url(source, query, page_size, cursor, start):
    if source == 'openalex':
        params = {'search': query, 'per-page': page_size, 'cursor': cursor}
        return 'https://api.openalex.org/works?' + urllib.parse.urlencode(params)
    params = {'search_query': query, 'start': start, 'max_results': page_size}
    return 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode(params)


def fetch(url, cache, allow_network, timeout):
    path = cache / (hashlib.sha256(url.encode()).hexdigest() + '.response') if cache else None
    if path and path.is_file():
        return path.read_bytes()
    if not allow_network:
        raise ValueError('network disabled; provide --fixture, a populated --cache, or --allow-network')
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(20_000_001)
    if len(data) > 20_000_000:
        raise ValueError('response exceeds 20 MB')
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def collect(source, query, limit, fixture=None, cache=None, allow_network=False, timeout=20):
    fixture_pages = None
    if fixture:
        if fixture.is_dir():
            fixture_pages = sorted(fixture.glob('*.json' if source == 'openalex' else '*.xml'))
            if not fixture_pages:
                raise ValueError('fixture directory contains no matching pages')
        else:
            fixture_pages = [fixture]
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError('limit must be between 1 and 1000')
    if source not in ('openalex', 'arxiv'):
        raise ValueError('invalid source')
    retrieved_at = dt.datetime.now(dt.timezone.utc).isoformat()
    records, seen, cursors = [], set(), set()
    cursor, start, page = '*', 0, 0
    # Bound requests even when responses contain duplicates or invalid records.
    max_pages = (limit + PAGE_SIZE - 1) // PAGE_SIZE + 10
    while len(records) < limit and page < max_pages:
        size = min(PAGE_SIZE, limit - len(records))
        if fixture_pages is not None:
            if page >= len(fixture_pages):
                break
            data = fixture_pages[page].read_bytes()
        else:
            if source == 'arxiv' and page > 0 and allow_network:
                time.sleep(3)
            data = fetch(make_url(source, query, size, cursor, start), cache, allow_network, timeout)
        parsed, next_cursor, count = parse_page(source, data, retrieved_at)
        page += 1
        for record in parsed:
            if record['id'] not in seen:
                seen.add(record['id'])
                records.append(record)
                if len(records) == limit:
                    break
        if not count:
            break
        if source == 'openalex':
            if not next_cursor or next_cursor == cursor or next_cursor in cursors:
                break
            cursors.add(next_cursor)
            cursor = next_cursor
        else:
            start += count
            if count < size:
                break
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', choices=['openalex', 'arxiv'], required=True)
    parser.add_argument('--query', default='', help='OpenAlex search text or arXiv API search_query')
    parser.add_argument('--limit', type=int, default=100, help='maximum records (1–1000)')
    parser.add_argument('--fixture', type=Path, help='offline response file or directory of ordered pages')
    parser.add_argument('--cache', type=Path, help='directory for URL-keyed raw response cache (no expiry)')
    parser.add_argument('--allow-network', action='store_true', help='explicitly permit public API requests')
    parser.add_argument('--timeout', type=float, default=20, help='network timeout in seconds (0 < timeout <= 120)')
    parser.add_argument('--output', type=Path, help='JSONL output path; defaults to stdout')
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= MAX_LIMIT:
        parser.error('limit must be between 1 and 1000')
    if not 0 < args.timeout <= 120:
        parser.error('timeout must be > 0 and <= 120 seconds')
    if not args.fixture and not args.query:
        parser.error('--query is required without --fixture')
    try:
        records = collect(args.source, args.query, args.limit, args.fixture, args.cache, args.allow_network, args.timeout)
        output = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records)
        if args.output:
            args.output.write_text(output, encoding='utf-8')
        else:
            sys.stdout.write(output)
    except (OSError, ValueError, ET.ParseError, urllib.error.URLError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
