"""Measure the on-disk index cache itself: write time, read time, file size.

The interesting comparison is read time vs the embedding pass it replaces (4.1 s for
1429 chunks of bge-m3, see README section 6). If reading the cache cost anything
close to re-embedding, the cache would not be worth its complexity.

Vectors here are random -- they have the same shape and byte size as real ones, and
the cost being measured is serialisation, not semantics.

    python scripts/bench_index_cache.py --chunks 1429 --dim 1024
"""

import argparse
import os
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.index.cache import load_corpus, save_corpus
from app.index.store import VectorStore
from app.models import Paper

TEXT = ('graph neural networks propagate messages along edges in a graph; '
        'we compare mini-batch and full-graph training on three benchmarks. ')


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--chunks', type=int, default=1429)
    parser.add_argument('--dim', type=int, default=1024)
    parser.add_argument('--papers', type=int, default=20)
    parser.add_argument('--text-chars', type=int, default=480)
    args = parser.parse_args()

    rng = random.Random(0)
    records = [{'paper_uid': 'arxiv:%d' % (index % args.papers),
                'chunk_index': index,
                'uid': 'arxiv:%d#%d' % (index % args.papers, index),
                'text': (TEXT * 10)[:args.text_chars]} for index in range(args.chunks)]
    vectors = [[rng.uniform(-1.0, 1.0) for _ in range(args.dim)]
               for _ in range(args.chunks)]
    store = VectorStore()
    store.add(vectors, records)
    papers = [Paper(source='arxiv', source_id=str(index), title='Paper %d' % index,
                    abstract=TEXT) for index in range(args.papers)]

    with tempfile.TemporaryDirectory() as directory:
        key = 'benchmark-key-000000'
        started = time.monotonic()
        path = save_corpus(directory, key, papers, store, 'bench|%d' % args.dim)
        save_seconds = time.monotonic() - started
        if path is None:
            print('cache write failed', file=sys.stderr)
            return 2
        size_mb = os.path.getsize(path) / 1e6
        started = time.monotonic()
        loaded = load_corpus(directory, key, tag='bench|%d' % args.dim,
                             embedder_dim=args.dim)
        load_seconds = time.monotonic() - started

    if loaded is None or len(loaded.store) != args.chunks:
        print('cache read failed or returned the wrong size', file=sys.stderr)
        return 2

    print('%d chunks x %d dims -> %.1f MB' % (args.chunks, args.dim, size_mb))
    print('write %.2f s' % save_seconds)
    print('read  %.2f s' % load_seconds)
    print('re-embedding the same batch with bge-m3 was 4.10 s (README section 6)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
