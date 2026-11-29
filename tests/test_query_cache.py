"""Query-vector cache: hit accounting, LRU bound, opt-out, delegation."""

import os
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.index.embedder import (DEFAULT_QUERY_CACHE_SIZE, Embedder, QueryCacheEmbedder,
                                with_query_cache)


class CountingEmbedder(Embedder):
    name = 'counting'
    dim = 4

    def __init__(self):
        self.single_calls = []
        self.batch_calls = []
        self.lock = threading.Lock()

    def embed(self, texts):
        with self.lock:
            self.batch_calls.append(list(texts))
        return [[float(len(text))] * self.dim for text in texts]

    def embed_one(self, text):
        with self.lock:
            self.single_calls.append(text)
        return [float(len(text))] * self.dim


class TestQueryCache(unittest.TestCase):
    def test_repeat_query_hits_the_cache(self):
        inner = CountingEmbedder()
        embedder = QueryCacheEmbedder(inner, size=8)
        first = embedder.embed_one('graph neural network')
        second = embedder.embed_one('graph neural network')
        self.assertEqual(first, second)
        self.assertEqual(inner.single_calls, ['graph neural network'])
        stats = embedder.stats()
        self.assertEqual((stats['hits'], stats['misses']), (1, 1))
        self.assertEqual(stats['hit_rate'], 0.5)

    def test_different_queries_are_separate_entries(self):
        inner = CountingEmbedder()
        embedder = QueryCacheEmbedder(inner, size=8)
        embedder.embed_one('a')
        embedder.embed_one('b')
        self.assertEqual(inner.single_calls, ['a', 'b'])
        self.assertEqual(embedder.stats()['entries'], 2)

    def test_lru_evicts_the_least_recently_used(self):
        inner = CountingEmbedder()
        embedder = QueryCacheEmbedder(inner, size=2)
        embedder.embed_one('a')
        embedder.embed_one('b')
        embedder.embed_one('a')      # hit -> a becomes most recent
        embedder.embed_one('c')      # miss -> b is evicted
        self.assertEqual(embedder.stats()['evictions'], 1)
        embedder.embed_one('b')      # b must be re-embedded
        self.assertEqual(inner.single_calls, ['a', 'b', 'c', 'b'])

    def test_size_zero_disables_the_cache(self):
        inner = CountingEmbedder()
        self.assertIs(with_query_cache(inner, 0), inner)
        embedder = QueryCacheEmbedder(inner, size=0)
        embedder.embed_one('x')
        embedder.embed_one('x')
        self.assertEqual(len(inner.single_calls), 2)

    def test_batch_calls_bypass_the_cache(self):
        # Indexing is cold by construction; caching its chunks would only waste memory.
        inner = CountingEmbedder()
        embedder = QueryCacheEmbedder(inner, size=8)
        embedder.embed(['chunk one', 'chunk two'])
        self.assertEqual(len(inner.batch_calls), 1)
        self.assertEqual(embedder.stats()['entries'], 0)

    def test_name_and_dim_delegate_to_the_wrapped_embedder(self):
        embedder = QueryCacheEmbedder(CountingEmbedder(), size=4)
        self.assertEqual(embedder.name, 'counting')
        self.assertEqual(embedder.dim, 4)

    def test_malformed_size_env_falls_back_to_default(self):
        saved = os.environ.get('EMBEDDING_QUERY_CACHE')
        try:
            for bad in ['BAAI/bge-m3', '', '  ', 'ten']:
                os.environ['EMBEDDING_QUERY_CACHE'] = bad
                embedder = with_query_cache(CountingEmbedder())
                self.assertIsInstance(embedder, QueryCacheEmbedder)
                self.assertEqual(embedder.size, DEFAULT_QUERY_CACHE_SIZE)
        finally:
            if saved is None:
                os.environ.pop('EMBEDDING_QUERY_CACHE', None)
            else:
                os.environ['EMBEDDING_QUERY_CACHE'] = saved

    def test_zero_env_disables_caching(self):
        saved = os.environ.get('EMBEDDING_QUERY_CACHE')
        try:
            os.environ['EMBEDDING_QUERY_CACHE'] = '0'
            inner = CountingEmbedder()
            self.assertIs(with_query_cache(inner), inner)
        finally:
            if saved is None:
                os.environ.pop('EMBEDDING_QUERY_CACHE', None)
            else:
                os.environ['EMBEDDING_QUERY_CACHE'] = saved

    def test_wrapping_twice_is_a_noop(self):
        once = with_query_cache(CountingEmbedder(), 4)
        self.assertIs(with_query_cache(once, 4), once)

    def test_concurrent_use_keeps_the_cache_bounded(self):
        inner = CountingEmbedder()
        embedder = QueryCacheEmbedder(inner, size=4)
        errors = []

        def worker(n):
            try:
                for _ in range(20):
                    embedder.embed_one('query ' + str(n % 8))
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(embedder.stats()['entries'], 4)


class TestServiceWiring(unittest.TestCase):
    def test_repeated_question_reuses_the_query_vector(self):
        from app.api.service import CorpusService
        from app.llm import ScriptedClient
        from app.models import Paper
        from app.sources.base import Source

        class FakeSource(Source):
            name = 'fake'

            def search(self, query, limit=10):
                return [Paper(source='arxiv', source_id='1', title='Graph Neural Networks',
                              abstract='Graph neural networks propagate messages along edges.')]

        inner = CountingEmbedder()
        service = CorpusService(llm=ScriptedClient(['Answer [1].', 'Answer again [1].']),
                                embedder=inner, source_factory=lambda names: [FakeSource()],
                                retriever='dense')
        service.ask('gnn', 'how do they pass messages?')
        calls_after_first = len(inner.single_calls)
        service.ask('gnn', 'how do they pass messages?')
        self.assertEqual(len(inner.single_calls), calls_after_first)
        self.assertGreaterEqual(service.embedder.stats()['hits'], 1)

    def test_health_reports_cache_counters(self):
        from fastapi.testclient import TestClient

        from app.api import create_app
        from app.api.service import CorpusService
        from app.index import HashingEmbedder

        service = CorpusService(embedder=HashingEmbedder(dim=32),
                                source_factory=lambda names: [])
        body = TestClient(create_app(service)).get('/api/health').json()
        self.assertIn('embedder_cache', body)
        self.assertEqual(body['embedder_cache']['entries'], 0)


if __name__ == '__main__':
    unittest.main()
