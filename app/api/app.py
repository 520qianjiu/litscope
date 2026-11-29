from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .service import CorpusService
from .ui import INDEX_HTML


class AskRequest(BaseModel):
    question: str
    topic: str = 'graph neural network'
    top_k: int = 5
    per_source: int = 8
    retriever: str = ''
    sources: Optional[List[str]] = None


def create_app(service: Optional[CorpusService] = None) -> FastAPI:
    svc = service or CorpusService()
    app = FastAPI(
        title='LitScope',
        version='0.1.0',
        description='Multi-source literature retrieval with citation-grounded answers',
    )

    @app.get('/', response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get('/api/health')
    def health(debug: int = 0) -> dict:
        body = {
            'status': 'ok',
            'embedder': svc.embedder.name,
            'retriever': svc.default_retriever,
            'cached_corpora': len(svc.cache),
            'llm': 'ready' if svc.llm_ready else 'not configured',
            'reranker': svc.reranker.name,
            'fulltext_enabled': svc.wants_fulltext(),
        }
        cache_stats = getattr(svc.embedder, 'stats', None)
        if callable(cache_stats):
            body['embedder_cache'] = cache_stats()
        body['index_cache'] = dict(svc.index_cache_stats,
                                   enabled=bool(svc.index_cache),
                                   ttl_hours=svc.index_cache_ttl)
        # Only expose the config report when something is actually wrong, so a healthy
        # deployment does not advertise its environment on a public URL.
        # ?debug=1 always returns the config report (key names only, never values) so a
        # misconfigured deployment can be diagnosed without opening the platform UI.
        if debug or svc.embedder_error or body['llm'] != 'ready':
            body['embedder_error'] = svc.embedder_error or None
            body['env'] = svc.config_report()
        return body

    @app.get('/api/search')
    def search(q: str = Query(..., min_length=2), limit: int = 10,
               sources: str = 'arxiv,crossref,pubmed') -> dict:
        chosen = [name.strip() for name in sources.split(',') if name.strip()]
        try:
            return svc.search(q, limit=limit, sources=chosen)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post('/api/ask')
    def ask(request: AskRequest) -> dict:
        if not request.question.strip():
            raise HTTPException(status_code=400, detail='question must not be empty')
        try:
            return svc.ask(request.topic, request.question, top_k=request.top_k,
                           per_source=request.per_source, sources=request.sources,
                           retriever=request.retriever)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)[:300]) from exc

    return app


app = create_app()
