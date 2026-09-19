from qdrant_client import QdrantClient, models
class HybridStore:
    def __init__(self,url,collection): self.client=QdrantClient(url=url); self.collection=collection
    def ensure(self,dense_size:int):
        names=[c.name for c in self.client.get_collections().collections]
        if self.collection not in names:
            self.client.create_collection(self.collection,
              vectors_config={"dense":models.VectorParams(size=dense_size,distance=models.Distance.COSINE)},
              sparse_vectors_config={"sparse":models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))})
    def upsert(self,products,dense,sparse):
        pts=[]
        for p,d,(idx,val) in zip(products,dense,sparse):
            pts.append(models.PointStruct(id=p.id,vector={"dense":d.tolist(),"sparse":models.SparseVector(indices=idx,values=val)},payload=p.model_dump()))
        self.client.upsert(self.collection,points=pts,wait=True)
    def dense_search(self,v,limit):
        return self.client.query_points(self.collection,query=v.tolist(),using="dense",limit=limit,with_payload=True).points
    def sparse_search(self,idx,val,limit):
        q=models.SparseVector(indices=idx,values=val)
        return self.client.query_points(self.collection,query=q,using="sparse",limit=limit,with_payload=True).points
    def get(self,ids):
        return {str(x.id):x.payload for x in self.client.retrieve(self.collection,ids=ids,with_payload=True)}
