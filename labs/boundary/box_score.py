"""Pure Python. Score all finite cases, including distributional differences."""
from pathlib import Path
from math import exp,fsum
from itertools import permutations,product
import json
def p(z):
    e=[exp(x-max(z)) for x in z]
    return [v/fsum(e) for v in e]
def top(z):return z.index(max(z))
def tv(x,y):return fsum(abs(a-b) for a,b in zip(p(x),p(y)))/2
def truth(i):return [i//4,i%4,int(i//4!=i%4)]
def fmt(i):return 'ABCD'[i//4]+'ABCD'[i%4]
def audit(dat):
    score=[0,0,0]
    tests=[[],[]]
    def n(key):return sum(r[key] for r in cases)
    for o,item in enumerate(dat['orders']):
        c=item['clean']
        for j in range(3):score[j]+=sum(top(x)==truth(i)[j] for i,x in enumerate(c[j]))
        for u in item['runs']:
            f=u['field'];q=[f,1-f,2]
            for i,k in enumerate(u['src']):
                new=truth(k)
                delta=[tv(u['scores'][j][i],c[j][k]) for j in q]
                a=[top(u['scores'][j][i]) for j in q]
                b=[top(c[j][k]) for j in q]
                base=all(top(c[j][i])==truth(i)[j] and top(c[j][k])==new[j] for j in q)
                tests[int(f!=o)].append(dict(o=o,old=fmt(i),new=fmt(k),flip=new[2]!=truth(i)[2],
                    clean=base,match=[a[l]==b[l] for l in range(3)],correct=[a[l]==new[q[l]] for l in range(3)],delta=delta))
    out=dict(clean=score)
    for label,src in zip(['first','last'],tests):
        for sub,fun in [('all',lambda t:True),('flip',lambda t:t['flip']),('both_clean',lambda t:t['clean']),('both_clean_flip',lambda t:t['clean'] and t['flip']),('AB',lambda t:t['o']==0),('BA',lambda t:t['o']==1)]:
            cases=[r for r in src if fun(r)]
            def sums(k):return [sum(r[k][j] for r in cases) for j in range(3)]
            witness=[r for r in cases if r['match']==[True,True,False]]
            out[label+'_'+sub]=dict(n=len(cases),agree=sums('match'),correct=sums('correct'),
               worst_tv=[max((r['delta'][j] for r in cases),default=None) for j in range(3)],
               tv_over_point02=[sum(r['delta'][j]>.02 for r in cases) for j in range(3)],witness=len(witness))
            if sub=='both_clean_flip' and witness:
                out[label+'_example']=max(witness,key=lambda w:w['delta'][2])
    return out
def cycle(a):
    def allcycles():
        for k in range(2,5):
            for rows in permutations(range(4),k):
                if rows[0]!=min(rows):continue
                for cols in permutations(range(4),k):
                    yield abs(fsum(a[i][j]-a[r][j] for i,r,j in zip(rows,rows[1:]+rows[:1],cols)))/(2*k),rows,cols
    return max(allcycles())
def additive(dat):
    out={}
    for o,it in enumerate(dat['orders']):
        for j,v in enumerate(it['clean']):
            for scale in ('prob','odds'):
                def val(z):
                    if scale=='prob':return p(z)[0]
                    return z[0]-z[1]
                m=[[val(v[a*4+b]) for b in range(4)] for a in range(4)]
                out[str(o)+'_'+str(j)+'_'+scale]=cycle(m)
    return out
if __name__=='__main__':
    data=json.loads(Path('boxes.json').read_text())
    result=audit(data)
    result['additive']=additive(data)
    Path('box_results.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,v in result.items():print(k,v)
