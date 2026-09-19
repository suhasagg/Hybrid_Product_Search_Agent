import os
QDRANT_URL=os.getenv("QDRANT_URL","http://localhost:6333")
COLLECTION=os.getenv("QDRANT_COLLECTION","products_v1")
DENSE_MODEL=os.getenv("DENSE_MODEL","BAAI/bge-large-en-v1.5")
SPARSE_MODEL=os.getenv("SPARSE_MODEL","naver/splade-cocondenser-ensembledistil")
