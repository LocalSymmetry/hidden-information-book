"""Evaluate all 128 site choices against the desired mixed prompt, plus a simple control."""
import json,collections
from pathlib import Path
from box_score import top,truth,tv,fmt,p
from cube_score import read,put,spectrum
def conflict(g,clean):
    assert g['order']==0 and g['shift']==1
    assert set(g['scores'])==set(map(str,range(128)))
    out=[]
    for k in range(16):
        i=g['src'][k];t=g['target'][k]
        want=truth(t)
        def record(m):
            z=g['scores'][str(m)]
            x=[top(z[j][k]) for j in range(3)]
            return dict(m=m,answer=x,min_top_gap=min(max(z[j][k])-sorted(z[j][k])[-2] for j in range(3)),
                  yes=p(z[2][k])[0],correct=[a==b for a,b in zip(x,want)],
                  tv=max(tv(z[j][k],clean[j][t]) for j in range(3)))
        r=list(map(record,range(128)))
        out.append(dict(old=fmt(k),donor=fmt(i),target=fmt(t),wanted=want,
              joint=sum(all(w['correct']) for w in r),letters=sum(all(w['correct'][:2]) for w in r),
              eq=sum(w['correct'][2] for w in r),yes_range=[min(w['yes'] for w in r),max(w['yes'] for w in r)],
              best_tv=min(w['tv'] for w in r),smallest_gap=min(w['min_top_gap'] for w in r),
              responses=len(set(tuple(w['answer']) for w in r))))
    return out
if __name__=='__main__':
    clean=read('boxes')['orders'][0]['clean']
    base=read('cube')['grid'];other=read('obstruction')['grid']
    ans=conflict(other,clean);put('obstruction_summary',ans)
    print('fixed pairs without any choice, without comparison, without both letters:',*[sum(t[j]==0 for t in ans) for j in ('joint','eq','letters')])
    print('first',ans[0])
    for g in (base,other):
        print('other',g['other'])
        for j in range(3):
            z=[[top(v) for v in g['scores'][str(m)][j]] for m in range(128)]
            flat=[[int(x==a) for x in row for a in range((4,4,2)[j])] for row in z]
            print(j,'choice essential',spectrum(flat)['essential'],'range',len(set(tuple(row) for row in z)))
    fresh=read('confirm')['grid']
    for m in (3,66):
        for shift in (False,True):
            rows=[g for g in fresh if bool(g['other'])==shift];facts=[]
            for g in rows:
                f=g['order'];z=g['scores'][str(m)]
                for k,t in enumerate(g['target']):
                    a,b,c=[top(q[k]) for q in z];facts.append((int(a!=b)==truth(t)[2],int(a!=b)==c,c==truth(g['src'][k])[2], [a,b][1-f]==truth(g['src'][k])[1-f]))
            print('mask,other,n,recomputed equality correct, agrees with model, donor eq, donor second',m,shift,len(facts),[sum(a) for a in zip(*facts)])
