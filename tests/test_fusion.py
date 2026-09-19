from app.fusion import rrf
def test_rrf_rewards_overlap():
 x=rrf(["a","b","c"],["c","a","d"])
 assert x[0][0] in {"a","c"} and x[0][1]>0
def test_channel_rank_preserved():
 d={x[0]:x for x in rrf(["a"],["b"])}
 assert d["a"][2]==1 and d["a"][3] is None
