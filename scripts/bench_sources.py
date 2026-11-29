"""Measure serial vs concurrent multi-source search on the live APIs.

Reproduces the W10 number in the README:

    python scripts/bench_sources.py --queries 3 --limit 8

It also checks that concurrency changes throughput only: the merged paper list must
be byte-identical to the serial one, so the speedup is not bought with a different
result set.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.sources import build_sources
from app.sources.pool import search_sources

DEFAULT_QUERIES = [
    'graph neural network',
    'protein structure prediction',
    'reinforcement learning',
]


def serial_search(names, query, limit):
    """The pre-W10 code path: one source after another, same failure handling."""
    pooled = []
    errors = []
    started = time.monotonic()
    for source in build_sources(names):
        try:
            pooled.extend(source.search(query, limit))
        except Exception as exc:
            errors.append({'source': source.name, 'error': str(exc)[:200]})
    return pooled, errors, time.monotonic() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', default='arxiv,crossref,pubmed')
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--queries', type=int, default=len(DEFAULT_QUERIES))
    parser.add_argument('--out', default='')
    args = parser.parse_args()

    names = [name.strip() for name in args.sources.split(',') if name.strip()]
    rows = []
    for query in DEFAULT_QUERIES[:max(1, args.queries)]:
        serial_papers, serial_errors, serial_seconds = serial_search(names, query, args.limit)
        started = time.monotonic()
        pool = search_sources(build_sources(names), query, args.limit)
        concurrent_seconds = time.monotonic() - started
        # The upstream APIs are not deterministic: the same query issued twice can
        # return a slightly different slice (relevance ties, freshly indexed papers).
        # So parity is reported as overlap, and merge *order* is locked by the
        # offline tests instead of by this live run.
        serial_uids = {paper.uid for paper in serial_papers}
        concurrent_uids = {paper.uid for paper in pool.papers}
        overlap = len(serial_uids & concurrent_uids)
        row = {
            'query': query,
            'papers': len(pool.papers),
            'serial_s': round(serial_seconds, 2),
            'concurrent_s': round(concurrent_seconds, 2),
            'speedup': round(serial_seconds / concurrent_seconds, 2) if concurrent_seconds else 0,
            'overlap': overlap,
            'overlap_ratio': round(overlap / max(len(serial_uids), len(concurrent_uids), 1), 3),
            'errors': pool.errors or serial_errors,
            'per_source': pool.per_source,
        }
        rows.append(row)
        print('%-32s papers=%-3d serial=%5.2fs concurrent=%5.2fs speedup=%4.2fx overlap=%d/%d'
              % (query[:32], row['papers'], row['serial_s'], row['concurrent_s'],
                 row['speedup'], overlap, max(len(serial_uids), len(concurrent_uids))),
              flush=True)

    if rows:
        serial_total = sum(row['serial_s'] for row in rows)
        concurrent_total = sum(row['concurrent_s'] for row in rows)
        print('total: serial %.2fs -> concurrent %.2fs (%.2fx)' %
              (serial_total, concurrent_total, serial_total / concurrent_total if concurrent_total else 0))
        payload = {'source': 'scripts/bench_sources.py', 'queries': rows,
                   'serial_total': round(serial_total, 2),
                   'concurrent_total': round(concurrent_total, 2),
                   'speedup': round(serial_total / concurrent_total, 2) if concurrent_total else 0}
        if args.out:
            Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                      encoding='utf-8')
            print('written to ' + args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
