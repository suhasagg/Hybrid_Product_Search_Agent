from pydantic import BaseModel, Field
class Product(BaseModel):
    id:str; title:str; description:str=""; brand:str=""; locale:str="us"
class SearchRequest(BaseModel):
    query:str=Field(min_length=1,max_length=512); limit:int=Field(10,ge=1,le=100)
class Hit(BaseModel):
    id:str; title:str; score:float; dense_rank:int|None=None; sparse_rank:int|None=None
