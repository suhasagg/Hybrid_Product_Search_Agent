from fastapi import FastAPI
from functools import lru_cache
from .models import SearchRequest
from .config import *
app=FastAPI(title="Hybrid Product Search Agent",version="1.0.0")
@lru_cache
def svc():
    from .encoders import DenseEncoder,SpladeEncoder
    from .store import HybridStore
    from .service import SearchService
    return SearchService(DenseEncoder(DENSE_MODEL),SpladeEncoder(SPARSE_MODEL),HybridStore(QDRANT_URL,COLLECTION))
@app.get("/healthz")
def health(): return {"status":"ok"}
@app.post("/v1/search")
def search(r:SearchRequest): return {"query":r.query,"hits":svc().search(r.query,r.limit)}
