import argparse, pandas as pd
from app.models import Product
from app.encoders import DenseEncoder,SpladeEncoder
from app.store import HybridStore
from app.config import *
def main():
 p=argparse.ArgumentParser(); p.add_argument("csv"); p.add_argument("--limit",type=int,default=10000); a=p.parse_args()
 df=pd.read_csv(a.csv).head(a.limit).fillna("")
 products=[Product(id=str(r.product_id),title=str(r.product_title),description=str(getattr(r,"product_description","")),brand=str(getattr(r,"product_brand",""))) for r in df.itertuples()]
 texts=[f"{x.title} {x.brand} {x.description}" for x in products]
 de=DenseEncoder(DENSE_MODEL); se=SpladeEncoder(SPARSE_MODEL); dense=de.encode(texts); sparse=[se.encode_one(t) for t in texts]
 st=HybridStore(QDRANT_URL,COLLECTION); st.ensure(len(dense[0])); st.upsert(products,dense,sparse); print("indexed",len(products))
if __name__=="__main__": main()
