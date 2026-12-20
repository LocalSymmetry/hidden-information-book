"""Recount the paper-screen sensitivity and verify the two-hit subset against gates.csv."""
from recount import rows,load
from collections import Counter,defaultdict
import json,math

def main():
    old=defaultdict(set);need=defaultdict(set);oldw=defaultdict(int)
    for r in rows('gates.csv'):
        for g in r['assigned'].split():old[r['suite'],g].add(int(r['row']))
        for g in r['necessary'].split():need[r['suite'],g].add(int(r['row']))
    for r in rows('spans.csv'):
        if float(r['local'])>=.7 and float(r['only'])<=.2 and float(r['off'])>=.7:
            k=r['suite'],r['group'],int(r['row'])
            oldw[k]=max(oldw[k],1+int(r['last'])-int(r['start']))
    data=list(rows('onehit.csv'));used=0;P1=True
    for suite in ('valid','wiki','entry','slots'):
        meta=load('wiki_banks.json' if suite in ('wiki','valid') else 'banks.json')
        for variant,group in meta['banks'].items():
            if not variant.startswith('paper_'):continue
            wins=Counter();outer=set();new=set()
            for g in group:
                n=len(set(i//9728 for i in meta['groups'][g]))
                records=[r for r in data if r['suite']==suite and r['group']==g]
                assert len(records)==len({r['row'] for r in records})
                assert {int(r['row']) for r in records if int(r['hits'])>=2}==old[suite,g]
                used+=len(records)
                for r in records:
                    j=int(r['row']);h=int(r['hits']);d=float(r['drop'])
                    assert 1<=h<=len(meta['groups'][g]) and math.isfinite(d) and d>=0
                    tests=json.loads(r['intervals'])
                    if h>=2:assert (d>=.7)==(j in need[suite,g])
                    if d>=.7:
                        assert len(tests)==n*(n+1)//2
                        assert set((a,b) for a,b,*_ in tests)=={(a,b) for a in range(n) for b in range(a,n)}
                        outer.add(j)
                    else:assert tests==[]
                    assert all(math.isfinite(v) and v>=0 for a,b,*t in tests for v in t)
                    width=max([1+b-a for a,b,x,y,z in tests if x>=.7 and y<=.2 and z>=.7]+[0])
                    if h>=2:assert width==oldw[suite,g,j]
                    if width and h==1:new.add(j)
                    wins[j]=max(width,wins[j])
            w=[sum(v>=t for v in wins.values()) for t in (1,4,12)]
            P1=P1 and w[0]==0
            print(suite,variant,'pairs',sum(1 for r in data if r['suite']==suite and r['group'] in group),
                  'assigned',len(wins),'necessary',len(outer),'covered',w,'with a one-hit pass',len(new))
    assert used==len(data)
    print('One-hit tests checked',used,'P1',P1)

if __name__=='__main__':main()
