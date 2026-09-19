from __future__ import annotations
import numpy as np
class DenseEncoder:
    def __init__(self, model_name:str):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer(model_name)
    def encode(self,texts:list[str])->np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)
class SpladeEncoder:
    def __init__(self, model_name:str):
        import torch
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        self.torch=torch; self.tok=AutoTokenizer.from_pretrained(model_name); self.model=AutoModelForMaskedLM.from_pretrained(model_name); self.model.eval()
    def encode_one(self,text:str)->tuple[list[int],list[float]]:
        t=self.torch
        x=self.tok(text,return_tensors="pt",truncation=True,max_length=256)
        with t.no_grad():
            logits=self.model(**x).logits
            w=t.max(t.log1p(t.relu(logits))*x["attention_mask"].unsqueeze(-1),dim=1).values[0]
        nz=t.nonzero(w,as_tuple=False).squeeze(-1)
        return nz.tolist(), w[nz].tolist()
