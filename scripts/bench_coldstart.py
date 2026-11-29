"""Cold start vs warm start, measured on the real service.

Run it twice: the first process builds the corpus (search + full-text download +
embedding) and writes the index cache; the second one should restore that index in
well under a second and only pay for retrieval against the query and generation.

    python scripts/bench_coldstart.py --topic "graph neural network" \
        --question "图神经网络靠什么机制传播信息？" --retriever fulltext --repeat 2

Prints the per-stage ``timings`` that /api/ask returns, so the number in the README
can be traced back to one field instead of a stopwatch around the whole process.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.service import CorpusService

DEFAULT_QUESTION = '图神经网络靠什么机制传播信息？'


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', default='graph neural network')
    parser.add_argument('--question', default=DEFAULT_QUESTION)
    parser.add_argument('--retriever', default='fulltext',
                        choices=['bm25', 'dense', 'fulltext'])
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--per-source', type=int, default=8)
    parser.add_argument('--cache-dir', default='.cache/index-bench')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--json-out', default='')
    args = parser.parse_args()

    service = CorpusService(retriever=args.retriever, index_cache=args.cache_dir)
    rows = []
    for attempt in range(1, max(1, args.repeat) + 1):
        started = time.monotonic()
        result = service.ask(args.topic, args.question, top_k=args.top_k,
                             per_source=args.per_source)
        elapsed = time.monotonic() - started
        timings = result.get('timings') or {}
        row = {
            'attempt': attempt,
            'wall_s': round(elapsed, 2),
            'timings': timings,
            'empty': result.get('empty'),
            'answer_chars': len(result.get('answer') or ''),
            'citations': len((result.get('citations') or {}).get('valid') or []),
            'invalid_citations': (result.get('citations') or {}).get('invalid') or [],
            'index_cache': timings.get('index_cache'),
            'fulltext_chunks': (result.get('corpus', {}).get('fulltext') or {}).get('chunks'),
            'embedder_cache': getattr(service.embedder, 'stats', lambda: {})(),
            'index_cache_stats': dict(service.index_cache_stats),
        }
        rows.append(row)
        print('attempt %d: wall %.2fs  cache=%s  chunks=%s  citations=%d  answer=%d chars'
              % (attempt, row['wall_s'], row['index_cache'], row['fulltext_chunks'],
                 row['citations'], row['answer_chars']), flush=True)
        print('  timings: ' + json.dumps(timings, ensure_ascii=False), flush=True)
        print('  embedder_cache: ' + json.dumps(row['embedder_cache'], ensure_ascii=False),
              flush=True)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
        print('written to ' + args.json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
