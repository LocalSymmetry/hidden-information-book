"""Pure Python. Freeze selection using just the discovery cube. Report all subsequent cases."""
from pathlib import Path
from box_score import tv,truth,p,top
from itertools import product
import json
def read(name):return json.loads(Path(name+'.json').read_text())
def put(name,d):Path(name+'.json').write_text(json.dumps(d,indent=1)+'\n')
def one(g,m):
    f=g['order']
    z=g['scores'][str(m)]
    item=clean['orders'][f]['clean']
    cases=[]
    for i,k in enumerate(g['target']):
        target=truth(k);order=[f,1-f,2]
        ok=[top(z[j][i])==target[j] for j in order]
        dist=[tv(z[j][i],item[j][k]) for j in order]
        cases.append((ok,dist,truth(i)[2]!=target[2]))
    return cases
def summary(cases):
    return dict(n=len(cases),correct=[sum(o[j] for o,d,f in cases) for j in range(3)],
        joint=sum(all(o) for o,d,f in cases),flip_correct=sum(o[2] and f for o,d,f in cases),
        flips=sum(f for o,d,f in cases),near=sum(max(d)<=.02 for o,d,f in cases),
        worst=[max(d[j] for o,d,f in cases) for j in range(3)])
def spectrum(vals):
    # bits of m give sites. Transform the columns of the outcome tensor.
    assert len(vals)==128
    w=[list(row) for row in vals]
    for j in range(7):
        for m in range(128):
            if m>>j&1:
                r=m^(1<<j);x,y=w[r],w[m]
                w[r]=[(a+b)/2 for a,b in zip(x,y)]
                w[m]=[(a-b)/2 for a,b in zip(x,y)]
    mass=[sum(x*x for x in row)/len(row) for row in w]
    assert abs(sum(mass)-sum(x*x for row in vals for x in row)/len(vals)/len(vals[0]))<1e-10
    return dict(weights=mass,order=[sum(v for i,v in enumerate(mass) if i.bit_count()==d) for d in range(8)],
               essential=[k for k in range(7) if any(v and i>>k&1 for i,v in enumerate(mass))])
if __name__=='__main__':
    clean=read('boxes');raw=read('cube')
    g=raw['grid'];print('sites',raw['info']['sites'])
    cases=[one(g,m) for m in range(128)];res=[summary(c) for c in cases]
    minima={}
    for k in ('joint','near'):
        ok=sorted([i for i,t in enumerate(res) if t[k]==16],key=lambda i:(i.bit_count(),i))
        assert ok
        minima[k]=ok[0]
        print(k,len(ok),'passed. Minimal masks',[v for v in ok if not any(i!=v and v&i==i for i in ok)])
    chosen=sorted(set([3]+list(minima.values())))
    if Path('selected.json').exists(): assert chosen==read('selected')
    else:put('selected',chosen)
    disc={'minima':minima,'details':res}
    for m in sorted(set(chosen+[0,1,2,127])):print('discovery',m,res[m])
    for j in range(3):
        s=spectrum([[int(row[0][j]) for row in c] for c in cases])
        disc['task'+str(j)]=s
        print(j,'by order',s['order'],'essential',s['essential'])
    put('discovery',disc)
    if Path('confirm.json').exists():
        rows=read('confirm')['grid'];assert len(rows)==23
        report={}
        for test in [0,1]:
            subset=[g for g in rows if bool(g['other'])==bool(test)]
            for m in chosen if test else sorted(set(chosen+[0,127])):
                c=sum((one(g,m) for g in subset),[])
                assert len(c)==(80 if not test else 288)
                s=summary(c)
                report[('distant' if test else 'matched')+str(m)]=s
                print('other' if test else 'same',m,s)
        put('confirmation',report)
