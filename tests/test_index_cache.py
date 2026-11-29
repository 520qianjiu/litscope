"""On-disk corpus cache: round-trip fidelity, defensive loading, service wiring."""

import json
import os
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.index.cache import (CACHE_VERSION, corpus_key, embedder_tag, load_corpus, resolve_dir,
                             save_corpus)
from app.index.embedder import HashingEmbedder
from app.index.pipeline import build_index
from app.index.store import VectorStore
from app.models import Paper
from app.sources.base import Source


def papers_fixture():
    return [Paper(source='arxiv', source_id='2406.00001', title='Graph Neural Networks',
                  abstract='Graph neural networks propagate messages along edges.',
                  authors=['A. Author'], year=2024, doi='10.1000/xyz',
                  merged_sources=['arxiv', 'crossref']),
            Paper(source='pubmed', source_id='99', title='Message Passing',
                  abstract='A study of message passing.')]


class CacheFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.papers = papers_fixture()
        self.store = build_index(self.papers, HashingEmbedder(dim=32))
        self.tag = 'hashing||32'
        self.key = corpus_key('graph neural network', 8, ['arxiv', 'crossref', 'pubmed'],
                              self.tag)

    def tearDown(self):
        self.tmp.cleanup()

    def save(self):
        path = save_corpus(self.dir, self.key, self.papers, self.store, self.tag)
        self.assertIsNotNone(path)
        return path

    def rewrite_meta(self, path, **changes):
        with zipfile.ZipFile(path) as archive:
            payload = {name: archive.read(name) for name in archive.namelist()}
        meta = json.loads(payload['meta.json'].decode('utf-8'))
        meta.update(changes)
        payload['meta.json'] = json.dumps(meta).encode('utf-8')
        with zipfile.ZipFile(path, 'w') as archive:
            for name, data in payload.items():
                archive.writestr(name, data)


class TestRoundTrip(CacheFixture):
    def test_papers_records_and_vectors_survive(self):
        self.save()
        loaded = load_corpus(self.dir, self.key, tag=self.tag)
        self.assertIsNotNone(loaded)
        self.assertEqual([paper.uid for paper in loaded.papers],
                         [paper.uid for paper in self.papers])
        self.assertEqual(loaded.papers[0].authors, ['A. Author'])
        self.assertEqual(loaded.papers[0].merged_sources, ['arxiv', 'crossref'])
        self.assertEqual(len(loaded.store), len(self.store))
        self.assertEqual(loaded.store.records[0]['text'], self.store.records[0]['text'])
        for got, want in zip(loaded.store.vectors[0], self.store.vectors[0]):
            self.assertAlmostEqual(got, want, places=6)

    def test_age_is_reported(self):
        self.save()
        loaded = load_corpus(self.dir, self.key, tag=self.tag)
        self.assertLess(loaded.age_hours, 0.01)


class TestDefensiveLoading(CacheFixture):
    def test_missing_file_is_not_an_error(self):
        self.assertIsNone(load_corpus(self.dir, 'nope', tag=self.tag))

    def test_corrupt_archive_returns_none(self):
        Path(self.dir, self.key + '.zip').write_bytes(b'not a zip at all')
        self.assertIsNone(load_corpus(self.dir, self.key, tag=self.tag))

    def test_version_bump_invalidates(self):
        path = self.save()
        self.rewrite_meta(path, version=CACHE_VERSION + 1)
        self.assertIsNone(load_corpus(self.dir, self.key, tag=self.tag))

    def test_key_mismatch_invalidates(self):
        path = self.save()
        self.rewrite_meta(path, key='other')
        self.assertIsNone(load_corpus(self.dir, self.key, tag=self.tag))

    def test_embedder_tag_mismatch_invalidates(self):
        self.save()
        self.assertIsNone(load_corpus(self.dir, self.key, tag='openai|bge-m3|1024'))

    def test_dimension_mismatch_invalidates(self):
        self.save()
        self.assertIsNone(load_corpus(self.dir, self.key, tag=self.tag, embedder_dim=1024))

    def test_expired_entry_invalidates(self):
        path = self.save()
        self.rewrite_meta(path, created=time.time() - 7200)
        self.assertIsNone(load_corpus(self.dir, self.key, tag=self.tag, ttl_hours=1))
        self.assertIsNotNone(load_corpus(self.dir, self.key, tag=self.tag, ttl_hours=3))

    def test_truncated_vector_blob_invalidates(self):
        path = self.save()
        with zipfile.ZipFile(path) as archive:
            payload = {name: archive.read(name) for name in archive.namelist()}
        payload['vectors.f32'] = payload['vectors.f32'][:-15]
        with zipfile.ZipFile(path, 'w') as archive:
            for name, data in payload.items():
                archive.writestr(name, data)
        self.assertIsNone(load_corpus(self.dir, self.key, tag=self.tag))

    def test_zero_ttl_disables_expiry(self):
        path = self.save()
        self.rewrite_meta(path, created=time.time() - 10 * 365 * 24 * 3600)
        self.assertIsNotNone(load_corpus(self.dir, self.key, tag=self.tag, ttl_hours=0))


class TestResolveDir(unittest.TestCase):
    def test_empty_and_off_values_disable(self):
        for value in ['', '  ', '0', 'off', 'false', 'no']:
            self.assertEqual(resolve_dir(value), '', msg=repr(value))

    def test_short_switch_uses_default_directory(self):
        for value in ['1', 'on', 'true', 'yes']:
            resolved = resolve_dir(value)
            self.assertTrue(resolved.endswith('litscope-index'), msg=value)

    def test_explicit_path_is_used_verbatim(self):
        self.assertEqual(resolve_dir('/var/cache/litscope'), '/var/cache/litscope')


class TestEmbedderTag(unittest.TestCase):
    def test_tag_separates_models_and_dimensions(self):
        self.assertEqual(embedder_tag(HashingEmbedder(dim=256)), 'hashing||256')
        self.assertNotEqual(embedder_tag(HashingEmbedder(dim=256)),
                            embedder_tag(HashingEmbedder(dim=1024)))


class FakeSource(Source):
    name = 'fake'

    def __init__(self):
        self.calls = 0

    def search(self, query, limit=10):
        self.calls += 1
        return [Paper(source='arxiv', source_id='1', title='Graph Neural Networks',
                      abstract='Graph neural networks propagate messages along edges.'),
                Paper(source='arxiv', source_id='2', title='Message Passing',
                      abstract='Messages are aggregated over neighbours in a graph.')]


class TestServiceIntegration(unittest.TestCase):
    def make_service(self, source, cache_dir):
        from app.api.service import CorpusService
        from app.llm import ScriptedClient

        return CorpusService(llm=ScriptedClient(['Answer [1].']),
                             embedder=HashingEmbedder(dim=64),
                             source_factory=lambda names: [source],
                             index_cache=cache_dir)

    def test_restart_does_not_re_search_or_re_embed(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            first = FakeSource()
            service = self.make_service(first, cache_dir)
            entry = service.corpus('gnn')
            self.assertEqual(first.calls, 1)
            self.assertEqual(entry['timings']['index_cache'], 'miss')
            self.assertEqual(service.index_cache_stats['writes'], 1)

            # New process, same config: the corpus comes off disk.
            second = FakeSource()
            restarted = self.make_service(second, cache_dir)
            loaded = restarted.corpus('gnn')
            self.assertEqual(second.calls, 0)
            self.assertEqual(loaded['timings']['index_cache'], 'hit')
            self.assertEqual(restarted.index_cache_stats['hits'], 1)
            self.assertEqual([paper.uid for paper in loaded['papers']],
                             [paper.uid for paper in entry['papers']])
            self.assertEqual(len(loaded['store']), len(entry['store']))

    def test_cache_disabled_writes_nothing(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            service = self.make_service(FakeSource(), '')
            service.corpus('gnn')
            self.assertEqual(os.listdir(cache_dir), [])
            self.assertEqual(service.index_cache_stats, {'hits': 0, 'misses': 0,
                                                         'writes': 0, 'errors': 0})

    def test_different_topic_does_not_collide(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            service = self.make_service(FakeSource(), cache_dir)
            service.corpus('gnn')
            other = FakeSource()
            restarted = self.make_service(other, cache_dir)
            restarted.corpus('protein folding')
            self.assertEqual(other.calls, 1)

    def test_health_reports_cache_state(self):
        from fastapi.testclient import TestClient

        from app.api import create_app

        with tempfile.TemporaryDirectory() as cache_dir:
            service = self.make_service(FakeSource(), cache_dir)
            body = TestClient(create_app(service)).get('/api/health').json()
            self.assertTrue(body['index_cache']['enabled'])
            self.assertEqual(body['index_cache']['ttl_hours'], 168)


class CountingLoader:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def __call__(self, papers, cache_dir=None):
        from app.fulltext import FullText, Section

        self.calls += 1
        if self.fail:
            raise AssertionError('full text loader must not run on a cache hit')
        return {paper.uid: FullText(source_id=paper.source_id, sections=[
            Section(name='METHODS', text='We compare three baselines on two datasets.'),
            Section(name='RESULTS', text='The model improves accuracy by four points.')])
            for paper in papers}


class TestFulltextPersistence(unittest.TestCase):
    """Full text is ~20x the abstract index; warm starts must not re-embed it."""

    def make_service(self, loader, cache_dir):
        from app.api.service import CorpusService
        from app.llm import ScriptedClient

        return CorpusService(llm=ScriptedClient(['Answer [1].']),
                             embedder=HashingEmbedder(dim=64),
                             source_factory=lambda names: [FakeSource()],
                             retriever='fulltext', fulltext_loader=loader,
                             index_cache=cache_dir)

    def test_warm_start_restores_the_fulltext_index_without_the_loader(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            loader = CountingLoader()
            first = self.make_service(loader, cache_dir).corpus('gnn')
            self.assertEqual(loader.calls, 1)
            self.assertGreater(len(first['fulltext_store']), 0)
            self.assertFalse(first['fulltext'].get('cached'))

            warm = self.make_service(CountingLoader(fail=True), cache_dir).corpus('gnn')
            self.assertEqual(warm['timings']['fulltext_cache'], 'hit')
            self.assertTrue(warm['fulltext']['cached'])
            self.assertEqual(len(warm['fulltext_store']), len(first['fulltext_store']))
            self.assertEqual(warm['fulltext']['chunks'], first['fulltext']['chunks'])
            self.assertEqual(warm['fulltext']['with_fulltext'],
                             first['fulltext']['with_fulltext'])

    def test_changing_the_fulltext_cap_invalidates_the_variant(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as cache_dir:
            with mock.patch('app.api.service.FULLTEXT_PAPERS', 2):
                self.make_service(CountingLoader(), cache_dir).corpus('gnn')
            loader = CountingLoader()
            with mock.patch('app.api.service.FULLTEXT_PAPERS', 1):
                entry = self.make_service(loader, cache_dir).corpus('gnn')
            self.assertEqual(loader.calls, 1, 'a different cap must rebuild, not reuse')
            self.assertNotIn('fulltext_cache', entry['timings'])

    def test_abstract_only_mode_never_writes_the_fulltext_variant(self):
        from app.api.service import CorpusService
        from app.llm import ScriptedClient

        with tempfile.TemporaryDirectory() as cache_dir:
            service = CorpusService(llm=ScriptedClient(['x [1].']),
                                    embedder=HashingEmbedder(dim=64),
                                    source_factory=lambda names: [FakeSource()],
                                    retriever='bm25', index_cache=cache_dir)
            service.corpus('gnn')
            names = os.listdir(cache_dir)
            self.assertEqual(len(names), 1)
            self.assertFalse(any('-fulltext-' in name for name in names))


class LateDimEmbedder(HashingEmbedder):
    """Mimics bge-m3: the dimension is only known after the first response.

    Regression guard for a real miss I caught on the live service -- the tag used to
    be computed lazily, so the writer saved under 'remote||64' while the reader
    looked for 'remote||0' and every warm start silently rebuilt.
    """

    name = 'remote'

    def __init__(self):
        super().__init__(dim=64)
        self.dim = 0

    def embed(self, texts):
        self.dim = 64  # discovered on the first response, like bge-m3's 1024
        return super().embed(texts)


class TestLateDimEmbedder(unittest.TestCase):
    def test_warm_start_still_hits_when_dim_is_discovered_late(self):
        from app.api.service import CorpusService
        from app.llm import ScriptedClient

        with tempfile.TemporaryDirectory() as cache_dir:
            service = CorpusService(llm=ScriptedClient(['a [1].']), embedder=LateDimEmbedder(),
                                    source_factory=lambda names: [FakeSource()],
                                    index_cache=cache_dir)
            first = service.corpus('gnn')
            self.assertEqual(first['timings']['index_cache'], 'miss')

            restarted = CorpusService(llm=ScriptedClient(['a [1].']), embedder=LateDimEmbedder(),
                                      source_factory=lambda names: [FakeSource()],
                                      index_cache=cache_dir)
            second = restarted.corpus('gnn')
            self.assertEqual(second['timings']['index_cache'], 'hit')
            self.assertEqual(len(second['store']), len(first['store']))


if __name__ == '__main__':
    unittest.main()
