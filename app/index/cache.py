"""Persist a built corpus index to disk.

Why: a cold question costs three network searches plus an embedding pass over every
chunk. The cache only lives in memory, so a process restart (a redeploy, a platform
idle-stop) pays all of it again. Persisting the finished index turns that into a
single file read.

Format is a single zip: ``meta.json`` (version, fingerprint, counts), ``papers.json``,
``records.json`` and ``vectors.f32`` (raw little-endian float32, no JSON float tax).
Writes go to a temporary file and are moved into place with ``os.replace`` so a
reader never sees a half-written archive.

Every read path is defensive: a truncated file, a version bump, a fingerprint
mismatch, a dimension mismatch or an expired entry all degrade to "no cache" and the
caller rebuilds. A cache must never be able to break a query.
"""

import hashlib
import json
import os
import sys
import time
import uuid
import zipfile
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..models import Paper
from .store import VectorStore

CACHE_VERSION = 1
DEFAULT_TTL_HOURS = 168
PAPER_FIELDS = ('source', 'source_id', 'title', 'abstract', 'authors', 'year', 'venue',
                'doi', 'url', 'citations', 'merged_sources')


@dataclass
class CachedCorpus:
    papers: List[Paper] = field(default_factory=list)
    store: Optional[VectorStore] = None
    created: float = 0.0
    meta: Dict = field(default_factory=dict)

    @property
    def age_hours(self) -> float:
        return max(0.0, (time.time() - self.created) / 3600.0)


def embedder_tag(embedder) -> str:
    """Stable identity for the embedder that produced the vectors.

    ``dim`` is included because a hash embedder with a different dimension produces
    incomparable vectors; ``model`` because switching bge-m3 to something else while
    keeping the same provider would otherwise silently reuse the old vectors.
    """
    if embedder is None:
        return 'none'
    return '|'.join([
        str(getattr(embedder, 'name', '') or type(embedder).__name__),
        str(getattr(embedder, 'model', '') or ''),
        str(getattr(embedder, 'dim', 0) or 0),
    ])


def corpus_key(topic: str, per_source: int, sources: Sequence[str], tag: str) -> str:
    payload = json.dumps([CACHE_VERSION, topic.strip().lower(), int(per_source),
                          list(sources), tag], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()[:20]


def resolve_dir(value: str) -> str:
    """'' disables the cache; '1'/'on'/'true' means 'use the default directory'."""
    raw = (value or '').strip()
    if not raw or raw.lower() in ('0', 'off', 'false', 'no'):
        return ''
    if raw.lower() in ('1', 'on', 'true', 'yes'):
        return os.path.join(os.environ.get('TMPDIR') or os.environ.get('TEMP')
                            or '/tmp', 'litscope-index')
    return raw


def _write_archive(path: Path, key: str, papers: List[Paper], records: List[dict],
                   vectors: List[List[float]], tag: str) -> None:
    flat = array('f')
    for vector in vectors:
        flat.extend(float(value) for value in vector)
    if sys.byteorder != 'little':
        flat.byteswap()
    dim = len(vectors[0]) if vectors else 0
    meta = {
        'version': CACHE_VERSION,
        'key': key,
        'created': time.time(),
        'papers': len(papers),
        'records': len(records),
        'dim': dim,
        'embedder': tag,
    }
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex[:8] + '.tmp')
    try:
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('meta.json', json.dumps(meta, ensure_ascii=False))
            archive.writestr('papers.json',
                             json.dumps([paper.to_dict() for paper in papers],
                                        ensure_ascii=False))
            archive.writestr('records.json', json.dumps(records, ensure_ascii=False))
            archive.writestr('vectors.f32', flat.tobytes())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _path(directory: str, key: str, variant: str = '') -> Path:
    """One archive per (key, variant). ``variant`` keeps the abstract and full-text
    indexes of the same corpus in separate files instead of one giant archive."""
    suffix = '-' + variant if variant else ''
    return Path(directory) / (key + suffix + '.zip')


def save_corpus(directory: str, key: str, papers: Sequence[Paper],
                store: VectorStore, tag: str, variant: str = '') -> Optional[Path]:
    if not directory:
        return None
    target = _path(directory, key, variant)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_archive(target, key, list(papers), store.records,
                       store.vectors, tag)
        return target
    except Exception:
        # A cache write failure is a performance problem, never a correctness one.
        return None


def _parse_papers(rows) -> List[Paper]:
    papers = []
    for row in rows or []:
        if not isinstance(row, dict):
            raise ValueError('paper row is not an object')
        fields = {name: row.get(name) for name in PAPER_FIELDS}
        fields['authors'] = list(fields.get('authors') or [])
        fields['merged_sources'] = list(fields.get('merged_sources') or [])
        papers.append(Paper(**fields))
    return papers


def load_corpus(directory: str, key: str, tag: str = '',
                ttl_hours: float = DEFAULT_TTL_HOURS,
                embedder_dim: int = 0,
                variant: str = '') -> Optional[CachedCorpus]:
    if not directory:
        return None
    path = _path(directory, key, variant)
    if not path.is_file():
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            meta = json.loads(archive.read('meta.json').decode('utf-8'))
            if int(meta.get('version') or 0) != CACHE_VERSION:
                return None
            if meta.get('key') != key:
                return None
            if tag and meta.get('embedder') != tag:
                return None
            created = float(meta.get('created') or 0)
            if ttl_hours and ttl_hours > 0 and (time.time() - created) > ttl_hours * 3600:
                return None
            dim = int(meta.get('dim') or 0)
            if embedder_dim and dim and dim != int(embedder_dim):
                return None
            papers = _parse_papers(json.loads(archive.read('papers.json').decode('utf-8')))
            records = json.loads(archive.read('records.json').decode('utf-8'))
            raw = archive.read('vectors.f32')
        flat = array('f')
        flat.frombytes(raw)
        if sys.byteorder != 'little':
            flat.byteswap()
        if dim <= 0 or len(flat) != len(records) * dim:
            return None
        if len(papers) != int(meta.get('papers') or 0):
            return None
        vectors = [flat[start:start + dim] for start in range(0, len(flat), dim)]
        store = VectorStore()
        store.add(vectors, records)
        return CachedCorpus(papers=papers, store=store, created=created, meta=meta)
    except Exception:
        # Corrupt / partially written / hand-edited archive: rebuild, do not raise.
        return None


def clear(directory: str, key: str = '') -> int:
    """Delete one entry (or everything). Used by the CLI and useful in tests."""
    if not directory:
        return 0
    base = Path(directory)
    removed = 0
    # key + '*' also removes the '-fulltext' variant of the same corpus.
    for path in base.glob((key or '*') + '*.zip'):
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed
