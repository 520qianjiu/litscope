"""Concurrent multi-source search.

The three adapters are independent network calls, so running them in sequence makes
the user wait for the sum of three round-trips. This module fans them out and
reassembles the results in the order the sources were requested, which keeps the
output deterministic (and therefore testable) while cutting wall-clock time to
roughly the slowest source.

Failure isolation is preserved: one source raising or timing out contributes an
entry to ``errors`` and the other sources still return their papers.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import List, Sequence

from ..models import Paper
from .base import Source

DEFAULT_SOURCE_CONCURRENCY = 3
ERROR_CHARS = 200


@dataclass
class PoolResult:
    papers: List[Paper] = field(default_factory=list)
    errors: List[dict] = field(default_factory=list)
    per_source: List[dict] = field(default_factory=list)
    elapsed: float = 0.0

    def to_dict(self) -> dict:
        return {
            'papers': len(self.papers),
            'errors': len(self.errors),
            'elapsed': round(self.elapsed, 2),
            'per_source': self.per_source,
        }


def _as_int(name: str, default: int) -> int:
    """Malformed env values degrade to the default -- a typo must never 500 a query."""
    raw = (os.environ.get(name) or '').strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _call(source: Source, query: str, limit: int) -> tuple:
    started = time.monotonic()
    try:
        papers = list(source.search(query, limit))
        error = ''
    except Exception as exc:  # noqa: BLE001 - one bad source must not sink the query
        papers = []
        error = (str(exc) or type(exc).__name__)[:ERROR_CHARS]
    return papers, error, round((time.monotonic() - started) * 1000, 1)


def search_sources(sources: Sequence[Source], query: str, limit: int = 10,
                   concurrency: int = 0) -> PoolResult:
    """Query every source and merge the papers, preserving source order."""
    items = list(sources)
    result = PoolResult()
    if not items:
        return result

    workers = min(concurrency or _as_int('SOURCE_CONCURRENCY', DEFAULT_SOURCE_CONCURRENCY),
                  len(items))
    started = time.monotonic()
    if workers <= 1:
        outcomes = [_call(source, query, limit) for source in items]
    else:
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # map keeps submission order, so merged output does not depend on
                # which source happened to answer first.
                outcomes = list(pool.map(lambda source: _call(source, query, limit), items))
        except RuntimeError:
            # Thread creation can fail under a hard thread cap; a serial retry is
            # still better than returning nothing.
            outcomes = [_call(source, query, limit) for source in items]
    result.elapsed = time.monotonic() - started

    for source, (papers, error, millis) in zip(items, outcomes):
        result.papers.extend(papers)
        if error:
            result.errors.append({'source': source.name, 'error': error})
        result.per_source.append({'source': source.name, 'papers': len(papers),
                                  'ms': millis, 'error': error or None})
    return result
