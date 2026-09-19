def rrf(dense:list[str], sparse:list[str], k:int=60)->list[tuple[str,float,int|None,int|None]]:
    dr={x:i+1 for i,x in enumerate(dense)}; sr={x:i+1 for i,x in enumerate(sparse)}
    ids=set(dr)|set(sr); out=[]
    for x in ids:
        score=(1/(k+dr[x]) if x in dr else 0)+(1/(k+sr[x]) if x in sr else 0)
        out.append((x,score,dr.get(x),sr.get(x)))
    return sorted(out,key=lambda z:z[1],reverse=True)
