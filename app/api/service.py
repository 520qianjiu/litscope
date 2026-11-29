import os
import tempfile
import time
from typing import Dict, List, Optional

from ..dedupe import dedupe
from ..fulltext import load_many
from ..index import HashingEmbedder, build_embedder, with_query_cache
from ..index.cache import (DEFAULT_TTL_HOURS, corpus_key, embedder_tag, load_corpus,
                           resolve_dir, save_corpus)
from ..index.pipeline import build_fulltext_index, build_index
from ..index.rerank import build_reranker
from ..index.retrievers import RerankedRetriever, TwoStageRetriever, build_retriever
from ..llm import LLMClient, build_llm
from ..rag import ask_with_retriever
from ..sources import build_sources
from ..sources.pool import search_sources

DEFAULT_SOURCES = ['arxiv', 'crossref', 'pubmed']
DEFAULT_RETRIEVER = (os.environ.get('LITSCOPE_RETRIEVER') or 'bm25').strip().lower()
FULLTEXT_RETRIEVER = 'fulltext'


def _as_int(name: str, default: int) -> int:
    """Tolerant parse: a typo degrades to the default instead of failing on import."""
    raw = (os.environ.get(name) or '').strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _as_float(name: str, default: float) -> float:
    raw = (os.environ.get(name) or '').strip()
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


RERANK_CANDIDATES = _as_int('RERANK_CANDIDATES', 20)
# Full text is only ever used by the second stage, which looks at a handful of
# shortlisted papers. Fetching bodies for the whole corpus multiplies first-request
# latency (PDF download + embedding) for no recall gain, so it is capped.
FULLTEXT_PAPERS = _as_int('LITSCOPE_FULLTEXT_PAPERS', 6)
SECRET_KEYS = {'DEEPSEEK_API_KEY', 'EMBEDDING_API_KEY'}
CONFIG_KEYS = [
    'LLM_PROVIDER',
    'DEEPSEEK_API_KEY',
    'DEEPSEEK_BASE_URL',
    'DEEPSEEK_MODEL',
    'EMBEDDING_PROVIDER',
    'EMBEDDING_BASE_URL',
    'EMBEDDING_API_KEY',
    'EMBEDDING_MODEL',
    'EMBEDDING_DIM',
    'EMBEDDING_NGRAM',
    'LITSCOPE_RETRIEVER',
    'LITSCOPE_FULLTEXT_PAPERS',
    'LITSCOPE_FULLTEXT_CONCURRENCY',
    'LITSCOPE_INDEX_CACHE',
    'LITSCOPE_INDEX_TTL',
    'SOURCE_CONCURRENCY',
    'EMBEDDING_BATCH',
    'EMBEDDING_CONCURRENCY',
    'EMBEDDING_QUERY_CACHE',
]


class CorpusService:
    def __init__(self, llm: Optional[LLMClient] = None, embedder=None,
                 source_factory=None, retriever: str = DEFAULT_RETRIEVER,
                 fulltext_loader=None, reranker=None, fulltext_cache: str = '',
                 index_cache: Optional[str] = None):
        self._llm = llm
        self.embedder_error = ''
        if embedder is not None:
            self.embedder = embedder
        else:
            try:
                self.embedder = build_embedder()
            except Exception as exc:
                # A config typo must not take the whole service down. Start with the
                # offline fallback and surface the real reason via /api/health.
                self.embedder_error = str(exc)[:300]
                try:
                    self.embedder = build_embedder('hashing')
                except Exception:
                    # Belt and braces: the fallback itself must never take the service down.
                    self.embedder = HashingEmbedder()
        # Dense retrieval pays one remote round-trip per query. Repeat questions are
        # common (UI retries, retriever switches, eval loops), so cache those vectors.
        self.embedder = with_query_cache(self.embedder)
        # Freeze the identity at startup: a remote embedder's dim is 0 until the first
        # response arrives, so computing it later would save under '...|1024' and look
        # up under '...|0', silently turning every warm start into a miss.
        self._embedder_tag = embedder_tag(self.embedder)
        self.source_factory = source_factory or build_sources
        self.default_retriever = retriever
        self.cache: Dict[str, dict] = {}
        self.fulltext_loader = fulltext_loader or load_many
        # Reranking is optional: if it is not configured the retriever simply falls
        # back to the incoming order rather than failing.
        try:
            self.reranker = reranker if reranker is not None else build_reranker()
        except Exception as exc:
            self.reranker = build_reranker('none')
            self.embedder_error = (self.embedder_error + ' | rerank: ' + str(exc)[:160]).strip(' |')
        self.fulltext_cache = fulltext_cache or os.environ.get('LITSCOPE_FULLTEXT_CACHE') or os.path.join(
            tempfile.gettempdir(), 'litscope-fulltext')
        # Off by default: unit tests and CI should never inherit a stale corpus from
        # a previous run. scripts/serve.py turns it on for the real service.
        self.index_cache = resolve_dir(index_cache if index_cache is not None
                                       else (os.environ.get('LITSCOPE_INDEX_CACHE') or ''))
        self.index_cache_ttl = _as_float('LITSCOPE_INDEX_TTL', DEFAULT_TTL_HOURS)
        self.index_cache_stats = {'hits': 0, 'misses': 0, 'writes': 0, 'errors': 0}

    def config_report(self) -> Dict[str, str]:
        # Non-secret values are shown verbatim so a misconfigured deployment can be
        # diagnosed from the outside. Secrets only ever report their presence.
        report = {}
        for key in CONFIG_KEYS:
            value = (os.environ.get(key) or '').strip()
            if not value:
                report[key] = 'MISSING'
            elif key in SECRET_KEYS:
                report[key] = 'set(len=' + str(len(value)) + ')'
            else:
                report[key] = value[:60]
        return report

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = build_llm()
        return self._llm

    @property
    def llm_ready(self) -> bool:
        try:
            return self.llm is not None
        except Exception:
            return False

    @staticmethod
    def cache_key(topic: str, per_source: int, sources: List[str]) -> str:
        return topic.strip().lower() + '|' + str(per_source) + '|' + ','.join(sources)

    def corpus(self, topic: str, per_source: int = 8, sources: Optional[List[str]] = None) -> dict:
        chosen = list(sources) if sources else list(DEFAULT_SOURCES)
        key = self.cache_key(topic, per_source, chosen)
        if key in self.cache:
            return self.cache[key]

        started = time.monotonic()
        entry = self._corpus_from_disk(topic, per_source, chosen, started)
        if entry is None:
            entry = self._build_corpus(topic, per_source, chosen, started)
        self.cache[key] = entry

        if self.wants_fulltext():
            entry['fulltext'] = self.load_fulltext(entry)
        entry['timings']['build_total'] = round(time.monotonic() - started, 2)
        return entry

    def _corpus_from_disk(self, topic: str, per_source: int, chosen: List[str],
                          started: float) -> Optional[dict]:
        if not self.index_cache:
            return None
        loaded = load_corpus(self.index_cache, self._disk_key(topic, per_source, chosen),
                             tag=self._cache_tag(), ttl_hours=self.index_cache_ttl,
                             embedder_dim=getattr(self.embedder, 'dim', 0) or 0)
        if loaded is None:
            self.index_cache_stats['misses'] += 1
            return None
        self.index_cache_stats['hits'] += 1
        entry = {
            'topic': topic,
            'per_source': per_source,
            'papers': loaded.papers,
            'store': loaded.store,
            'errors': [],
            'sources': chosen,
            'retrievers': {},
            'fulltext_store': None,
            'fulltext': None,
            # A cache hit has no network or embedding stage; reporting the load time
            # separately keeps the timeline honest instead of showing fake zeros.
            'timings': {'sources': 0.0, 'abstract_index': 0.0,
                        'index_cache_load': round(time.monotonic() - started, 2),
                        'index_cache': 'hit'},
        }
        if self.wants_fulltext():
            # The full-text index is persisted separately (it is ~20x bigger), so a
            # warm start does not have to re-chunk and re-embed 1500 passages.
            began = time.monotonic()
            cached = load_corpus(self.index_cache, self._disk_key(topic, per_source, chosen),
                                 tag=self._cache_tag(), ttl_hours=self.index_cache_ttl,
                                 embedder_dim=getattr(self.embedder, 'dim', 0) or 0,
                                 variant=self._fulltext_variant())
            if cached is not None:
                entry['fulltext_store'] = cached.store
                entry['fulltext'] = self._fulltext_summary(cached.store, len(loaded.papers))
                entry['timings']['fulltext_index'] = round(time.monotonic() - began, 2)
                entry['timings']['fulltext_cache'] = 'hit'
        return entry

    def _fulltext_variant(self) -> str:
        # The number of papers that get a full text is part of the index identity:
        # raising the cap must not silently reuse an index built at the old cap.
        return 'fulltext-' + str(FULLTEXT_PAPERS)

    @staticmethod
    def _fulltext_summary(store, total_papers: int = 0) -> dict:
        records = store.records
        with_fulltext = len({record.get('paper_uid') for record in records})
        return {
            'papers': total_papers or with_fulltext,
            'with_fulltext': with_fulltext,
            'chunks': len(records),
            'sections': len({record.get('section') for record in records
                             if record.get('section')}),
            'error': '',
            'cached': True,
        }

    def _build_corpus(self, topic: str, per_source: int, chosen: List[str],
                      started: float) -> dict:
        # The three adapters are independent network calls; running them serially
        # made first paint wait for the sum of three round-trips.
        outcome = search_sources(self.source_factory(chosen), topic, per_source)
        pooled = outcome.papers
        errors = outcome.errors
        searched = time.monotonic()

        papers = dedupe(pooled)
        store = build_index(papers, self.embedder)
        indexed = time.monotonic()
        entry = {
            'topic': topic,
            'per_source': per_source,
            'papers': papers,
            'store': store,
            'errors': errors,
            'sources': chosen,
            'retrievers': {},
            'fulltext_store': None,
            'fulltext': None,
            # Stage timings travel with the API response so a cold start can be
            # attributed to one stage instead of guessed at.
            'timings': {'sources': round(searched - started, 2),
                        'abstract_index': round(indexed - searched, 2),
                        'index_cache': 'miss' if self.index_cache else 'off'},
        }
        self._save_to_disk(topic, per_source, chosen, papers, store, entry['timings'])
        return entry

    def _cache_tag(self) -> str:
        return self._embedder_tag

    def _disk_key(self, topic: str, per_source: int, chosen: List[str]) -> str:
        return corpus_key(topic, per_source, chosen, self._cache_tag())

    def _save_to_disk(self, topic: str, per_source: int, chosen: List[str], papers,
                      store, timings: dict) -> None:
        if not self.index_cache:
            return
        began = time.monotonic()
        saved = save_corpus(self.index_cache, self._disk_key(topic, per_source, chosen),
                            papers, store, self._cache_tag())
        timings['index_cache_save'] = round(time.monotonic() - began, 2)
        if saved is None:
            self.index_cache_stats['errors'] += 1
            timings['index_cache'] = 'write-failed'
        else:
            self.index_cache_stats['writes'] += 1

    def wants_fulltext(self) -> bool:
        return (self.default_retriever == FULLTEXT_RETRIEVER
                or (os.environ.get('LITSCOPE_FULLTEXT') or '').strip().lower()
                in ('1', 'true', 'yes', 'on'))

    def load_fulltext(self, entry: dict) -> dict:
        """Fetch bodies for the corpus and index them. Never raises: a topic where no
        full text is available simply keeps using the abstract index."""
        if entry.get('fulltext_store') is not None and entry.get('fulltext'):
            return entry['fulltext']
        papers = entry['papers']
        timings = entry.setdefault('timings', {})
        summary = {'papers': len(papers), 'with_fulltext': 0, 'chunks': 0, 'error': ''}
        started = time.monotonic()
        try:
            fetched = self.fulltext_loader(papers[:FULLTEXT_PAPERS], cache_dir=self.fulltext_cache)
        except Exception as exc:
            summary['error'] = type(exc).__name__
            timings['fulltext_fetch'] = round(time.monotonic() - started, 2)
            return summary
        timings['fulltext_fetch'] = round(time.monotonic() - started, 2)
        usable = sum(1 for value in fetched.values() if getattr(value, 'ok', False))
        summary['with_fulltext'] = usable
        if not usable:
            # Surface *why* nothing came back: 'arxiv blocked the IP' and 'this topic
            # has no open-access papers' need very different responses.
            summary['error'] = 'no full text available'
            summary['reasons'] = [
                {'paper': uid, 'reason': (getattr(value, 'error', '') or 'unknown')[:90]}
                for uid, value in list(fetched.items())[:4]
            ]
            return summary
        started = time.monotonic()
        try:
            store, stats = build_fulltext_index(papers, self.embedder, fetched)
        except Exception as exc:
            summary['error'] = type(exc).__name__
            timings['fulltext_index'] = round(time.monotonic() - started, 2)
            return summary
        timings['fulltext_index'] = round(time.monotonic() - started, 2)
        entry['fulltext_store'] = store if len(store) else None
        summary['chunks'] = stats['chunks']
        summary['sections'] = len(stats['sections'])
        if self.index_cache and entry['fulltext_store'] is not None:
            # Persist it too: this index is the expensive half of a cold start.
            began = time.monotonic()
            saved = save_corpus(self.index_cache,
                                self._disk_key(entry['topic'], entry.get('per_source', 8),
                                               list(entry.get('sources') or DEFAULT_SOURCES)),
                                papers, store, self._cache_tag(),
                                variant=self._fulltext_variant())
            timings['index_cache_save'] = round(
                timings.get('index_cache_save', 0.0) + time.monotonic() - began, 2)
            if saved is not None:
                self.index_cache_stats['writes'] += 1
            else:
                self.index_cache_stats['errors'] += 1
        return summary

    def base_retriever_for(self, entry: dict, kind: str):
        name = (kind or self.default_retriever or DEFAULT_RETRIEVER).strip().lower()
        cache = entry.setdefault('retrievers', {})
        if name not in cache:
            if name == FULLTEXT_RETRIEVER and entry.get('fulltext_store') is not None:
                two_stage = TwoStageRetriever(entry['store'], entry['fulltext_store'],
                                              self.embedder, name='two-stage')
                cache[name] = RerankedRetriever(two_stage, self.reranker,
                                                candidates=RERANK_CANDIDATES,
                                                name='fulltext+' + self.reranker.name)
            else:
                fallback = 'dense' if name == FULLTEXT_RETRIEVER else name
                cache[name] = build_retriever(fallback, entry['store'], self.embedder)
        return cache[name]

    def retriever_for(self, entry: dict, kind: str = ''):
        return self.base_retriever_for(entry, kind)

    def search(self, query: str, limit: int = 10, sources: Optional[List[str]] = None) -> dict:
        chosen = list(sources) if sources else list(DEFAULT_SOURCES)
        outcome = search_sources(self.source_factory(chosen), query, limit)
        papers = dedupe(outcome.papers)
        return {
            'query': query,
            'raw': len(outcome.papers),
            'count': len(papers),
            'papers': [paper.to_dict() for paper in papers],
            'errors': outcome.errors,
            'source_timings': outcome.per_source,
            'elapsed': round(outcome.elapsed, 2),
        }

    def ask(self, topic: str, question: str, top_k: int = 5, per_source: int = 8,
            sources: Optional[List[str]] = None, retriever: str = '') -> dict:
        started = time.monotonic()
        entry = self.corpus(topic, per_source, sources)
        corpus_ready = time.monotonic()
        engine = self.retriever_for(entry, retriever)
        result = ask_with_retriever(question, engine, self.llm, top_k=top_k)
        answered = time.monotonic()
        # corpus_wait is ~0 on a cache hit; otherwise it is the full build time.
        result['timings'] = dict(entry.get('timings') or {})
        result['timings'].update({'corpus_wait': round(corpus_ready - started, 2),
                                  'answer': round(answered - corpus_ready, 2)})
        result['corpus'] = {
            'topic': topic,
            'papers': len(entry['papers']),
            'chunks': len(entry['store']),
            'errors': entry['errors'],
            'fulltext': entry.get('fulltext'),
            'reranker': self.reranker.name,
            # Enough metadata for the UI to render a citation as "title, year, link"
            # instead of a bare arXiv id. Counts alone force the reader to trust them.
            'paper_index': [{'uid': paper.uid, 'title': paper.title, 'year': paper.year,
                             'source': paper.source, 'url': paper.url,
                             'doi': paper.doi} for paper in entry['papers']],
        }
        return result
