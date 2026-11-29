"""Multi-source fan-out: concurrency, deterministic merge order, failure isolation."""

import os
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models import Paper
from app.sources.base import Source
from app.sources.pool import search_sources


class Flight:
    """Shared in-flight counter across sources: proves the fan-out, per source is 1."""

    def __init__(self):
        self.lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0

    def enter(self):
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)

    def leave(self):
        with self.lock:
            self.in_flight -= 1


class SlowSource(Source):
    def __init__(self, name, delay=0.08, count=2, error=None, flight=None):
        self.name = name
        self.delay = delay
        self.count = count
        self.error = error
        self.flight = flight or Flight()
        self.calls = 0

    def search(self, query, limit=10):
        self.calls += 1
        self.flight.enter()
        try:
            time.sleep(self.delay)
            if self.error:
                raise RuntimeError(self.error)
            return [Paper(source=self.name, source_id=self.name + '-' + str(i),
                          title=self.name + ' paper ' + str(i), abstract='body ' + str(i))
                    for i in range(min(self.count, limit))]
        finally:
            self.flight.leave()


class TestConcurrentSearch(unittest.TestCase):
    def setUp(self):
        self.saved = os.environ.get('SOURCE_CONCURRENCY')

    def tearDown(self):
        if self.saved is None:
            os.environ.pop('SOURCE_CONCURRENCY', None)
        else:
            os.environ['SOURCE_CONCURRENCY'] = self.saved

    def test_three_sources_run_concurrently(self):
        # 3 x 0.08 s serial is 0.24 s; concurrently it must be near 0.08 s.
        flight = Flight()
        sources = [SlowSource('a', flight=flight), SlowSource('b', flight=flight),
                   SlowSource('c', flight=flight)]
        result = search_sources(sources, 'graph neural network', limit=5)
        self.assertEqual(len(result.papers), 6)
        self.assertLess(result.elapsed, 0.19)
        self.assertGreater(flight.max_in_flight, 1)

    def test_merge_order_follows_source_order_not_completion_order(self):
        # The first source is the slowest: a completion-order merge would put it last.
        sources = [SlowSource('slow', delay=0.12), SlowSource('fast', delay=0.01),
                   SlowSource('mid', delay=0.05)]
        result = search_sources(sources, 'query', limit=3)
        self.assertEqual([paper.source for paper in result.papers],
                         ['slow', 'slow', 'fast', 'fast', 'mid', 'mid'])

    def test_one_failing_source_does_not_sink_the_others(self):
        sources = [SlowSource('ok'), SlowSource('broken', error='upstream 503'),
                   SlowSource('also-ok')]
        result = search_sources(sources, 'query', limit=5)
        self.assertEqual(len(result.papers), 4)
        self.assertEqual(len(result.errors), 1)
        self.assertEqual(result.errors[0]['source'], 'broken')
        self.assertIn('upstream 503', result.errors[0]['error'])

    def test_errors_are_reported_in_source_order(self):
        sources = [SlowSource('first', error='boom'), SlowSource('second', error='bang')]
        result = search_sources(sources, 'query')
        self.assertEqual([item['source'] for item in result.errors], ['first', 'second'])

    def test_concurrency_one_stays_serial(self):
        flight = Flight()
        sources = [SlowSource('a', delay=0.02, flight=flight),
                   SlowSource('b', delay=0.02, flight=flight)]
        result = search_sources(sources, 'query', concurrency=1)
        self.assertEqual(result.papers and len(result.papers), 4)
        self.assertEqual(flight.max_in_flight, 1)

    def test_garbage_concurrency_falls_back_instead_of_crashing(self):
        os.environ['SOURCE_CONCURRENCY'] = 'three-ish'
        result = search_sources([SlowSource('a'), SlowSource('b')], 'query')
        self.assertEqual(len(result.papers), 4)

    def test_empty_source_list(self):
        result = search_sources([], 'query')
        self.assertEqual(result.papers, [])
        self.assertEqual(result.errors, [])
        self.assertEqual(result.elapsed, 0.0)

    def test_per_source_report_is_complete(self):
        result = search_sources([SlowSource('a'), SlowSource('b', error='nope')], 'query')
        report = {item['source']: item for item in result.per_source}
        self.assertEqual(report['a']['papers'], 2)
        self.assertEqual(report['b']['papers'], 0)
        self.assertEqual(report['b']['error'], 'nope')
        self.assertGreaterEqual(report['a']['ms'], 0.0)


class TestServiceUsesPool(unittest.TestCase):
    def test_corpus_search_is_concurrent_and_reports_timings(self):
        from app.api.service import CorpusService
        from app.index import HashingEmbedder
        from app.llm import ScriptedClient

        sources = [SlowSource('a', delay=0.08), SlowSource('b', delay=0.08)]
        service = CorpusService(llm=ScriptedClient(['x [1].']),
                                embedder=HashingEmbedder(dim=64),
                                source_factory=lambda names: list(sources))
        entry = service.corpus('gnn')
        self.assertEqual(len(entry['papers']), 4)
        self.assertLess(entry['timings']['sources'], 0.15)

    def test_search_endpoint_payload_includes_source_timings(self):
        from app.api.service import CorpusService
        from app.index import HashingEmbedder

        service = CorpusService(embedder=HashingEmbedder(dim=64),
                                source_factory=lambda names: [SlowSource('a')])
        body = service.search('graph', limit=3)
        self.assertEqual(body['count'], 2)
        self.assertEqual(body['source_timings'][0]['source'], 'a')
        self.assertIn('elapsed', body)


if __name__ == '__main__':
    unittest.main()
