"""Reconstruct every prose certificate and keep inference grouped by article."""
from pathlib import Path
import json
import numpy as np
def main():
    g=json.load(open('wiki_graph.json'))
    b=json.load(open('wiki_banks.json'))
    h=json.load(open('wiki_split.json'))
    z=dict(np.load('wiki.npz',allow_pickle=False))
    doc=z['doc']; n=len(doc)
    assert np.array_equal(doc,np.array(h['offsets'][1])[:,0])
    assert not set(doc)&{i for i,j in h['offsets'][0]}
    top=(z['top'].astype(int)+np.arange(14)[None,:,None]*9728).reshape(n,-1)
    spans=np.load('wiki_spans.npy',allow_pickle=False)
    assert np.isfinite(spans).all() and spans.shape[1]==8
    r={}; banks={};wins={}
    for j,(name,c) in enumerate(b['groups'].items()):
        layers=sorted(i//9728 for i in c)
        assert layers==sorted(i//9728 for i in b['groups']['c'+name[1:]])
        nl=len(set(layers))
        assert nl>0
        local=spans[spans[:,0]==j]
        assigned=(np.isin(top,c).sum(1)>=2)
        drop=z['ns_'+name+'_drop']
        assert np.array_equal(assigned,z['ns_'+name+'_assigned'])
        assert np.array_equal(assigned,drop>=0)
        necessary=drop>=.7
        assert len(local)==int(necessary.sum())*nl*(nl+1)//2
        assert np.array_equal(np.unique(local[:,1]),np.flatnonzero(necessary))
        assert len(set(map(tuple,local[:,1:4])))==len(local)
        good=local[(local[:,4]>=.7)&(local[:,5]>=.7)&(local[:,6]<=.2)&(local[:,7]>=.7)]
        width=np.zeros(n,int)
        np.maximum.at(width,good[:,1].astype(int),(good[:,3]-good[:,2]+1).astype(int))
        assert np.array_equal(z['ns_'+name+'_width'],width) and np.array_equal(z['ns_'+name+'_full'],width==nl)
        r[name]=dict(n=len(c),layers=nl,assigned=int(assigned.sum()),necessary=int(necessary.sum()),full=int((width==nl).sum()),passed=int((width>=1).sum()))
    for key,keys in b['banks'].items():
        def union(m):
            return np.maximum.reduce([z['ns_'+k+'_'+m] for k in keys]) if keys else np.zeros(n)
        w=union('width');wins[key]=w>=1
        banks[key]=dict(groups=len(keys),unique_groups=len({tuple(sorted(b['groups'][k])) for k in keys}),assigned=int(union('assigned').sum()),necessary=int((union('drop')>=.7).sum()),tests=sum(r[k]['assigned'] for k in keys),
                    full=int(union('full').sum()),width=[int((w>=q).sum()) for q in (1,4,12)],maximum=int(w.max()))
    paired={};rng=np.random.default_rng(20261220)
    docs=np.unique(doc)
    ix=rng.integers(0,len(docs),size=(20000,len(docs)))
    for key in ['short','paper']:
        A=wins[key+'_cpm']; B=wins[key+'_signed'];D=B.astype(float)-A
        counts=np.array([(doc==i).sum() for i in docs])
        sums=np.array([D[doc==i].sum() for i in docs])
        raw=sums[ix].sum(1)/counts[ix].sum(1)
        paired[key]=dict(both=int((A&B).sum()),only_cpm=int((A&~B).sum()),only_signed=int((B&~A).sum()),
                    neither=int((~A&~B).sum()),net=float(D.mean()),article_ci=np.quantile(raw,[.025,.975]).tolist(),
                    gained_on_articles=int((sums>0).sum()),lost_on_articles=int((sums<0).sum()))
    N1=bool(b['banks']['paper_cpm']) and paired['paper']['net']>=.02 and wins['paper_signed'].sum()>=wins['paper_absolute'].sum()
    N2=any(s['width'][1]>0 for s in banks.values())
    result=dict(n=n,discovery=len(h['offsets'][0]),articles=len(docs),grid=g['grid'],nodes=g['nodes'],edges=g['edges'],
            hubs=g['hubs'],mean_clean_peak=float(z['clean_peak'].mean()),spans=len(spans),banks=banks,groups=r,paired=paired,
            qualified=[k for k,v in r.items() if v['n']==7 and v['full']>=100],plan={'N1':bool(N1),'N2':bool(N2)})
    Path('prose.json').write_text(json.dumps(result,indent=2)+'\n')
    print('articles',len(docs),'N',n,'spans',len(spans),result['plan'],result['qualified'])
    print(banks,paired)
if __name__=='__main__':main()
