import hashlib
import json
import math
import os
import threading
import time
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import List, Sequence

from ..config import HTTP_TIMEOUT

DEFAULT_HASHING_DIM = 256
DEFAULT_HASHING_NGRAM = 3
DEFAULT_EMBEDDING_CONCURRENCY = 4
DEFAULT_QUERY_CACHE_SIZE = 256


def _as_int(name: str, default: int) -> int:
    # A malformed numeric env var must never take the service down. Fall back to the
    # default instead of raising: this exact crash happened when EMBEDDING_DIM held a
    # model name (BAAI/bge-m3) and int() blew up at import time.
    raw = (os.environ.get(name) or '').strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _as_count(name: str, default: int) -> int:
    """Like _as_int but 0 is a meaningful value ('disable this cache'), not garbage."""
    raw = (os.environ.get(name) or '').strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(0, value)


class Embedder:
    name = 'base'
    dim = 0

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]


class HashingEmbedder(Embedder):
    name = 'hashing'

    def __init__(self, dim: int = DEFAULT_HASHING_DIM, ngram: int = DEFAULT_HASHING_NGRAM):
        self.dim = int(dim)
        self.ngram = int(ngram)

    def _tokens(self, text: str) -> List[str]:
        cleaned = ''.join(ch.lower() if ch.isalnum() else ' ' for ch in (text or ''))
        words = [w for w in cleaned.split() if w]
        tokens = list(words)
        for word in words:
            if len(word) <= self.ngram:
                tokens.append(word)
                continue
            for start in range(len(word) - self.ngram + 1):
                tokens.append(word[start:start + self.ngram])
        return tokens

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for token in self._tokens(text):
                digest = hashlib.md5(token.encode('utf-8')).digest()
                slot = int.from_bytes(digest[:4], 'big') % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vector[slot] += sign
            norm = math.sqrt(sum(value * value for value in vector))
            if norm > 0:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


class OpenAICompatEmbedder(Embedder):
    name = 'openai-compatible'

    def __init__(self, base_url: str, api_key: str, model: str, dim: int = 0,
                 batch_size: int = 64, timeout: float = 0):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.model = model
        self.dim = int(dim)
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout or HTTP_TIMEOUT)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        # Full-text indexing produces thousands of chunks; a single request would
        # time out, so requests are batched. Batches are also sent with bounded
        # concurrency: the call is network-bound, and four in-flight requests turn
        # a serial chain of ~20 round-trips into a handful of waves. Results are
        # reassembled in input order so vectors stay aligned with their chunks.
        items = list(texts)
        if not items:
            return []
        size = _as_int('EMBEDDING_BATCH', self.batch_size)
        batches = [items[start:start + size] for start in range(0, len(items), size)]
        workers = min(_as_int('EMBEDDING_CONCURRENCY', DEFAULT_EMBEDDING_CONCURRENCY),
                      len(batches))
        vectors: List[List[float]] = []
        if workers <= 1:
            for batch in batches:
                vectors.extend(self._embed_batch(batch))
            return vectors
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch_vectors in pool.map(self._embed_batch, batches):
                vectors.extend(batch_vectors)
        return vectors

    def _embed_batch(self, batch: Sequence[str], attempts: int = 3) -> List[List[float]]:
        payload = {'model': self.model, 'input': list(batch)}
        body = json.dumps(payload).encode('utf-8')
        last_error = 'unknown'
        for attempt in range(attempts):
            request = urllib.request.Request(
                self.base_url + '/embeddings',
                data=body,
                headers={
                    'Content-Type': 'application/json',
                    'Authorization': 'Bearer ' + self.api_key,
                },
                method='POST',
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode('utf-8', errors='replace'))
                rows = sorted(data.get('data') or [], key=lambda row: row.get('index', 0))
                vectors = [[float(v) for v in row.get('embedding') or []] for row in rows]
                if vectors and not self.dim:
                    self.dim = len(vectors[0])
                return vectors
            except Exception as exc:
                last_error = type(exc).__name__
                if attempt + 1 < attempts:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError('embedding request failed after %d attempts: %s'
                           % (attempts, last_error))


class QueryCacheEmbedder(Embedder):
    """LRU cache in front of a remote embedder, for single-query vectors only.

    Index building embeds thousands of chunks exactly once, so caching there buys
    nothing. Queries are different: the same question is asked repeatedly (retry
    after a timeout, switching retriever in the UI, an eval loop over retrievers),
    and each miss costs a network round-trip of roughly 200 ms. Batch calls are
    passed straight through -- they are cold by construction.
    """

    def __init__(self, inner: Embedder, size: int = DEFAULT_QUERY_CACHE_SIZE):
        self.inner = inner
        self.size = max(0, int(size))
        self._lock = threading.Lock()
        self._cache = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def dim(self) -> int:
        return self.inner.dim

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return self.inner.embed(texts)

    def embed_one(self, text: str) -> List[float]:
        if self.size <= 0:
            return self.inner.embed_one(text)
        key = text if isinstance(text, str) else str(text)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self.hits += 1
                return list(cached)
        vector = self.inner.embed_one(text)
        with self._lock:
            self.misses += 1
            if len(self._cache) >= self.size:
                self._cache.popitem(last=False)
                self.evictions += 1
            self._cache[key] = list(vector)
        return vector

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                'size': self.size,
                'entries': len(self._cache),
                'hits': self.hits,
                'misses': self.misses,
                'evictions': self.evictions,
                'hit_rate': round(self.hits / total, 3) if total else 0.0,
            }


def with_query_cache(embedder: Embedder, size: int = None) -> Embedder:
    """Wrap an embedder with the query cache, unless it is already wrapped.

    EMBEDDING_QUERY_CACHE=0 disables it; a malformed value keeps the default so a
    typo cannot silently turn caching off (or take the service down).
    """
    if isinstance(embedder, QueryCacheEmbedder):
        return embedder
    if size is None:
        size = _as_count('EMBEDDING_QUERY_CACHE', DEFAULT_QUERY_CACHE_SIZE)
    return embedder if size <= 0 else QueryCacheEmbedder(embedder, size)


def build_embedder(name: str = '') -> Embedder:
    provider = (name or os.environ.get('EMBEDDING_PROVIDER') or 'hashing').strip().lower()
    if provider in ('hashing', 'local', 'offline'):
        return HashingEmbedder(
            dim=_as_int('EMBEDDING_DIM', DEFAULT_HASHING_DIM),
            ngram=_as_int('EMBEDDING_NGRAM', DEFAULT_HASHING_NGRAM),
        )
    if provider in ('openai', 'openai-compatible', 'siliconflow', 'zhipu'):
        base_url = (os.environ.get('EMBEDDING_BASE_URL') or '').strip()
        api_key = (os.environ.get('EMBEDDING_API_KEY') or '').strip()
        model = (os.environ.get('EMBEDDING_MODEL') or '').strip()
        missing = [key for key, value in (
            ('EMBEDDING_BASE_URL', base_url),
            ('EMBEDDING_API_KEY', api_key),
            ('EMBEDDING_MODEL', model),
        ) if not value]
        if missing:
            raise ValueError('embedding provider ' + provider + ' needs: ' + ', '.join(missing))
        return OpenAICompatEmbedder(base_url, api_key, model, dim=_as_int('EMBEDDING_DIM', 0))
    raise ValueError('unknown embedding provider: ' + provider)
