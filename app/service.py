from concurrent.futures import ThreadPoolExecutor
from .fusion import rrf
class SearchService:
    def __init__(self,dense,sparse,store): self.dense=dense; self.sparse=sparse; self.store=store
    def search(self,q,limit=10):
        dv=self.dense.encode([q])[0]; si,sv=self.sparse.encode_one(q); n=max(limit*5,50)
        with ThreadPoolExecutor(max_workers=2) as ex:
            a=ex.submit(self.store.dense_search,dv,n); b=ex.submit(self.store.sparse_search,si,sv,n)
            dh=a.result(); sh=b.result()
        fused=rrf([str(x.id) for x in dh],[str(x.id) for x in sh])
        top=fused[:limit]; payload=self.store.get([x[0] for x in top])
        return [{"id":i,"title":payload.get(i,{}).get("title",""),"score":s,"dense_rank":dr,"sparse_rank":sr} for i,s,dr,sr in top]
