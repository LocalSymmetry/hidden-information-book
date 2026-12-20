"""Verify the public tables and predeclared comparisons with standard Python 3.10 or newer."""
from pathlib import Path
import csv,json,math,itertools
from collections import Counter,defaultdict
from statistics import mean
def file(name):
    return Path(__file__).resolve().parent/name
def load(name):
    return json.loads(file(name).read_text(encoding='utf8'))
def rows(name):
    files=sorted(file('.').glob('spans_*.csv')) if name=='spans.csv' else [file(name)]
    for fn in files:
        with fn.open(encoding='utf8',newline='') as f:yield from csv.DictReader(f)
def close(a,b):
    assert abs(a-b)<1e-5,(a,b)
def main():
    if not __debug__:raise RuntimeError("Do not disable assertions")
    result=load('results.json'); wiki=load('prose.json')
    edits=list(rows('edits.csv'))
    assert len(edits)==1024 and len(set((r['suite'],r['world'],r['row']) for r in edits))==1024
    totals=Counter(); summaries={}
    for suite,data in result['template'].items():
        rr=[r for r in edits if r['suite']==suite]
        assert len(rr)==data['n']==512
        assert sum(map(lambda r:int(r['clean']),rr))==data['clean_correct']
        assert all(int(r['distinct'])==1 for r in rr)
        for method,reference in data['methods'].items():
            v=defaultdict(list); sh=defaultdict(list); hits=Counter()
            def col(name):return method+'_'+name
            for r in rr:
                idx=r['world']
                v[idx].append(float(r[col('tv')]))
                sh[idx].append(float(r[col('sham')]))
                if r[col('role')]=='D':hits[idx]+=1
            assert len(v)==64 and all(len(x)==8 for x in v.values())
            assert sum(hits.values())==reference['donor_first']
            assert sum(h==8 for h in hits.values())==reference['donor_all']
            assert sum(int(r[col('damage')]) for r in rr)==reference['sham_damage']
            close(mean(max(x) for x in v.values()),reference['mean_worst_tv'])
            close(mean(max(x) for x in sh.values()),reference['mean_worst_sham'])
            close(mean(float(r[col('norm')]) for r in rr),reference['mean_norm'])
            totals[method]+=sum(hits.values())
    print("Donor choices out of 1024",dict(totals))
    spans=defaultdict(dict)
    for s in rows('spans.csv'):
        ix=(s['suite'],int(s['row']),s['group']); j=int(s['start']),int(s['last'])
        drop,l,y,z=(float(s[k]) for k in ('drop','local','only','off'))
        assert drop>=.7 and j not in spans[ix] and min(l,y,z)>=0 and all(math.isfinite(x) for x in (drop,l,y,z))
        spans[ix][j]=l>=.7 and y<=.2 and z>=.7
    rec=list(rows('gates.csv'))
    count=0
    matched=load("matched.json")
    validation=matched['valid']
    extra=dict(n=validation['n'],banks={bank+'_'+method:validation[bank]['native'][method]
        for bank in ('short','paper') for method in ('cpm','signed','absolute')})
    for suite,data in list(result['template'].items())+[('wiki',wiki),('valid',extra)]:
        meta=load('wiki_banks.json' if suite in ('wiki','valid') else 'banks.json')
        g=meta['groups']; bank=meta['banks'].copy()
        if suite not in ('wiki','valid'):bank.update(single_pooled=['pooled'],single_paired=['paired'])
        for k,m in g.items():
            assert len(set(m))==len(m) and len(m)<=128
            if k[0] in 'pas' and k[1:].isdigit():
                assert Counter(x//9728 for x in g['c'+k[1:]])==Counter(x//9728 for x in m)
        subset=[r for r in rec if r['suite']==suite]
        assert sorted(int(r['row']) for r in subset)==list(range(data['n']))
        summary={n:Counter() for n in bank}
        shared=defaultdict(Counter)
        won=defaultdict(set)
        for r in subset:
            assigned=set(r['assigned'].split());necessary=set(r['necessary'].split())
            assert necessary<=assigned<=set(g)
            w={};full=set()
            for k in necessary:
                l=len(set(i//9728 for i in g[k]))
                tests=spans[(suite,int(r['row']),k)]
                assert set(tests)=={(a,b) for a in range(l) for b in range(a,l)}
                count+=len(tests)
                w[k]=max([b-a+1 for (a,b),passed in tests.items() if passed]+[0])
                if w[k]==l:full.add(k)
            if suite in ('wiki','valid'):
                for family in ('short','paper'):
                    names=('cpm','signed','absolute')
                    same=[tup for tup in zip(*(bank[family+'_'+s] for s in names)) if assigned.issuperset(tup)]
                    for i,name in enumerate(names):
                        u=shared[family,name]
                        u['pairs']+=len(same);u['exposed']+=int(bool(same))
                        u['necessary']+=int(any(t[i] in necessary for t in same))
                        u['full']+=int(any(t[i] in full for t in same))
                        u['spans']+=sum(len(spans[(suite,int(r['row']),t[i])]) for t in same if t[i] in necessary)
                        mx=max([w.get(t[i],0) for t in same]+[0])
                        if mx>0:won[family,name].add(int(r['row']))
                        for l in (1,4,12):u[l]+=mx>=l
            for label,members in bank.items():
                c=summary[label]; c['assigned']+=bool(assigned.intersection(members))
                c['necessary']+=bool(necessary.intersection(members));c['full']+=bool(full.intersection(members))
                mx=max([w.get(k,0) for k in members]+[0])
                for l in (1,4,12):c[l]+=mx>=l
        for k,c in summary.items():
            ref=data['banks'][k]
            for a in ('assigned','necessary','full'):assert c[a]==ref['exposed' if suite=='valid' and a=='assigned' else a],(suite,k,a,c[a],ref)
            assert [c[l] for l in (1,4,12)]==ref['width']
        for (family,name),v in shared.items():
            q=matched[suite][family]['common'][name]
            for k in ('pairs','exposed','necessary','full','spans'):assert q[k]==v[k],(suite,name,k)
            assert q['width']==[v[l] for l in (1,4,12)]
        if shared:
            for family in ('short','paper'):
                for label,c in matched[suite][family]['common']['contrasts'].items():
                    a,b=label.split('_vs_')
                    A,B=won[family,a],won[family,b]
                    assert (len(A&B),len(A-B),len(B-A),len(subset)-len(A|B))==tuple(c[k] for k in ('both','left_only','right_only','neither'))
                    close((len(A)-len(B))/len(subset),c['delta'])
        print(suite, {k:v[1] for k,v in summary.items()})
        if shared:print('Common screen', {k:v[1] for k,v in shared.items()})
    assert sum(map(len,spans.values()))==count
    print("Checked",count,"spans and",len(rec),"gate rows")
    print("Copy predictions",result['plan'],"Prose predictions",wiki['plan'],"Confirmation",validation['plan'])
if __name__=='__main__':main()
