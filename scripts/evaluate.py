import math
def mrr(ranks): return sum(1/r for r in ranks if r)/max(1,len(ranks))
def recall_at_k(results,relevant,k): return len(set(results[:k])&set(relevant))/max(1,len(relevant))
def ndcg_at_k(results,relevant,k):
 rel=[1 if x in relevant else 0 for x in results[:k]]
 dcg=sum(v/math.log2(i+2) for i,v in enumerate(rel)); ideal=sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
 return dcg/ideal if ideal else 0
