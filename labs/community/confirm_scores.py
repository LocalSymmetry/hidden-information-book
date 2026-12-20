"""Matched common eligibility. Run with NumPy after validation.py."""
from pathlib import Path
from collections import Counter
import json,numpy as np
from itertools import combinations
from hashlib import sha256

def result(suite):
    assert suite in ('wiki','valid')
    meta=json.loads(Path('wiki_banks.json').read_text())
    z=dict(np.load(suite+'.npz',allow_pickle=False))
    spans=np.load(suite+'_spans.npy',allow_pickle=False)
    assert np.isfinite(spans).all()
    doc=z['doc'];docs=np.unique(doc);n=len(doc)
    top=(z['top'].astype(np.int32)+np.arange(14)[None,:,None]*9728).reshape(n,-1)
    if suite=='valid':
        sel=json.loads(Path('valid_split.json').read_text())
        assert sha256(Path('wiki_banks.json').read_bytes()).hexdigest()==sel['bank']
        assert np.array_equal([p[0] for p in sel['offsets']],doc)
    full_checks={}
    for i,(k,group) in enumerate(meta['groups'].items()):
        a=np.isin(top,group).sum(axis=1)>=2
        assert np.array_equal(a,z['ns_'+k+'_assigned'])
        mask=z['ns_'+k+'_drop']>=.7
        assert np.all(a[mask])
        layers=Counter(x//9728 for x in group)
        assert layers==Counter(x//9728 for x in meta['groups']['c'+k[1:]])
        l=len(layers);v=spans[spans[:,0]==i]
        assert np.array_equal(np.unique(v[:,1]),np.flatnonzero(mask))
        assert len(v)==int(mask.sum())*l*(l+1)//2
        assert len(set(tuple(r) for r in v[:,1:4]))==len(v)
        hits=v[(v[:,4]>=.7)&(v[:,5]>=.7)&(v[:,6]<=.2)&(v[:,7]>=.7)]
        width=np.zeros(n,int)
        np.maximum.at(width,hits[:,1].astype(int),(hits[:,3]-hits[:,2]+1).astype(int))
        assert np.array_equal(width,z['ns_'+k+'_width'])
        assert np.array_equal(width==l,z['ns_'+k+'_full'])
        full_checks[k]=int((width==l).sum())
    rng=np.random.default_rng(191220)
    ix=rng.integers(0,len(docs),size=(20000,len(docs)))
    size=np.array([(doc==i).sum() for i in docs])
    def compare(a,b):
        d=a.astype(float)-b
        total=np.array([d[doc==i].sum() for i in docs])
        samples=total[ix].sum(1)/size[ix].sum(1)
        # Descriptive percentile intervals. For the two claimed comparisons use alpha/2 lower tails.
        return dict(both=int((a&b).sum()),left_only=int((a&~b).sum()),right_only=int((~a&b).sum()),neither=int((~a&~b).sum()),
                    delta=float(d.mean()),article_ci=np.quantile(samples,[.025,.975]).tolist(),
                    article_wins=int((total>0).sum()),article_losses=int((total<0).sum()))
    out=dict(n=n,articles=len(docs),spans=len(spans),qualified=[k for k,v in full_checks.items() if v>=100 and len(meta['groups'][k])==7],
             clean_peak=float(z['clean_peak'].mean()))
    names=['cpm','signed','absolute']
    for bank in ('short','paper'):
        gr={m:meta['banks'][bank+'_'+m] for m in names}
        assert len({tuple(k[1:] for k in gr[m]) for m in names})==1
        def stack(m,what):
            return np.stack([z['ns_'+k+'_'+what] for k in gr[m]]) if gr[m] else np.zeros((1,n))
        native={m:stack(m,'assigned').astype(bool) for m in names}
        common=np.logical_and.reduce(list(native.values()))
        stats={}
        for regime in ('common','native'):
            r={};w={}
            for m in names:
                use=common if regime=='common' else native[m]
                hits=use&(stack(m,'drop')>=.7)
                width=np.max(stack(m,'width')*use,axis=0)
                w[m]=(width>=1)
                extra=sum(int(a.sum())*(lambda l:l*(l+1)//2)(len(set(v//9728 for v in meta['groups'][k]))) for a,k in zip(hits,gr[m]))
                r[m]=dict(pairs=int(use.sum()),exposed=int(use.any(axis=0).sum()),necessary=int(hits.any(axis=0).sum()),
                    spans=extra,full=int((stack(m,'full')*use).any(axis=0).sum()),width=[int((width>=j).sum()) for j in (1,4,12)])
            r['contrasts']={m+'_vs_'+p:compare(w[m],w[p]) for m,p in [('absolute','cpm'),('signed','cpm'),('absolute','signed')]}
            stats[regime]=r
        out[bank]=stats
    s=out['short']['common']
    if suite=='valid':
        out['plan']=dict(C1=s['absolute']['width'][0]>s['cpm']['width'][0],C2=s['signed']['width'][0]>=s['cpm']['width'][0],
                        C3=s['cpm']['width'][2]>s['signed']['width'][2],C4=out['paper']['native']['cpm']['width'][0]<n*.01)
    return out
if __name__=='__main__':
    res={}
    for item in ('wiki','valid'):
        if Path(item+'.npz').exists():
            r=result(item);res[item]=r
            print(item, r['n'],r['articles'],r['spans'],r['qualified'],r.get('plan'))
            for k in ('short','paper'):
                for rule in ('common','native'):
                    print(k,rule,[(m,v['pairs'],v['exposed'],v['necessary'],v['width'],v['spans'])for m,v in r[k][rule].items() if m!='contrasts'])
            print(r['short']['common']['contrasts'])
    Path('matched.json').write_text(json.dumps(res,indent=2)+'\n')
