"""Summarize paired outcomes. This stage runs with NumPy alone."""
from pathlib import Path
import numpy as np,json,math,itertools
from collections import Counter
from hashlib import sha256

def world(x):return x.reshape(-1,8)
def worst(x):return world(x).max(1)
def four(x):return int(world(x).all(1).sum())
def count(x):return int(np.sum(x))
def avg(x):return round(float(np.mean(x)),7)
def win(z,n,m):
    return z[n+'_swap_'+m]
def test(split,meta,seed):
    groups=meta['groups']; be=meta['banks']
    mat=np.load(split+'.npz',allow_pickle=False)
    z={k:mat[k] for k in mat}
    assert all(np.isfinite(a).all() for a in z.values())
    n=len(z['ans']);i=np.arange(n)
    assert n==512 and (z['row']==i%8).all() and (z['tag']==i//8).all()
    rng=np.random.default_rng(seed)
    sel=rng.integers(0,n//8,size=(20000,n//8))
    radius=math.sqrt(2*math.log(20/.05)/(n/8))
    def ci(x):
        v=np.quantile(x[sel].mean(1),[.025,.975])
        return [avg(x),*[round(float(m),6) for m in v],round(float(x.mean()-radius),6)]
    a=z['winner'];d=i^3
    assert (z['ans']!=z['ans'][d]).all() and (z['ans']==z['ans'][i^5]).all()
    separate=np.logical_and.reduce([a[i^x]!=a[i^y] for x,y in itertools.combinations(range(4),2)])
    ref_sep=np.logical_and.reduce([z['distance'+str(j)][d]>.2 for j in (1,2,3)])
    ok=(a==z['ans'])
    out=dict(n=n,clean_correct=count(ok),clean_all=four(ok),ties=count(z['tie']),
             different_four=count(separate),distinct_donor=count(ref_sep),
             clean_sham_tv=avg(z['distance5']),unchanged_worst=avg(worst(z['distance3'])),
             original_stays=count(a==a[d]),prompt_roles=int(len(set(a.tolist()))))
    keys=[s[:-len('_swap_top')] for s in z if s.endswith('_swap_top')]
    report={};pareto={}
    for k in keys:
        b=win(z,k,'top')
        sr=win(z,k,'donorTV');sh=z[k+'_control_oldTV']
        changed=(a!=b);hit=(b==a[d]);tt=(b==z['ans'][d])
        labels={}
        for j,role in enumerate(('old','address','table','donor')):
            fits=(win(z,k,role+'TV')<=.10)
            isolated=np.logical_and.reduce([z['distance'+str(h)][i^j]>.20 for h in (1,2,3)])
            labels[role]=count(fits&isolated)
        assert sum(labels.values())<=n
        report[k]=dict(donor_first=count(hit),donor_correct=count(tt),
            donor_all=four(hit),correct_all=four(tt),changed=count(changed),
            wins_given_four=count(hit&separate),other_given_four=count(separate&np.logical_and.reduce([b!=a[i^j] for j in range(4)])),
            clean_first=count(b==a),mean_tv=avg(sr),mean_worst_tv=avg(worst(sr)),
            mean_sham_tv=avg(sh),mean_worst_sham=avg(worst(sh)),sham_damage=count(z[k+'_control_top']!=a), 
            mean_norm=avg(win(z,k,'norm')),zeros=count(win(z,k,'norm')==0),isolated=labels,
            clean_kl=avg(win(z,k,'oldKL')),first4=[count(separate&(b==a[i^j])) for j in range(4)])
        delta=worst(sr)-worst(win(z,'paired','donorTV'))
        sham=worst(sh)-worst(z['paired_control_oldTV'])
        pareto[k]=dict(improvement=ci(delta),sham_improvement=ci(sham))
    out['methods']=report;out['paired_gain']=pareto
    spans=np.load(split+'_spans.npy',allow_pickle=False)
    assert np.isfinite(spans).all()
    # Recompute certificates from scalar rows without trusting the assembled summary.
    results={};bank_masks={}
    for j,key in enumerate(groups):
        r=spans[spans[:,0]==j]
        assigned=z['ns_'+key+'_assigned']
        drop=z['ns_'+key+'_drop']
        assert np.array_equal(drop>=0,assigned.astype(bool))
        nlayer=len(set(x//meta['d'] for x in groups[key]))
        outer=drop>=.7
        assert len(r)==count(outer)*nlayer*(nlayer+1)//2, (key,nlayer,len(r),count(outer))
        if r.size:
            assert np.all(np.abs(drop[r[:,1].astype(int)]-r[:,4])<1e-5)
            assert np.all(r[:,4]>=.7)
        hits=r[(r[:,5]>=.7)&(r[:,6]<=.2)&(r[:,7]>=.7)]
        width=np.zeros(n,int)
        np.maximum.at(width,hits[:,1].astype(int),(hits[:,3]-hits[:,2]+1).astype(int))
        assert np.array_equal(z['ns_'+key+'_width'],width)
        assert np.array_equal(z['ns_'+key+'_full'],width==nlayer)
        results[key]=dict(size=len(groups[key]),layers=nlayer,assigned=count(assigned),necessary=count(outer),span_rows=len(r),
                        by_span=[count(width>=q) for q in (1,4,12)],full=count(width==nlayer))
    out['groups']=results
    report_banks={}
    for label,g in {**be,'single_pooled':['pooled'],'single_paired':['paired']}.items():
        def union(typ):
            return np.maximum.reduce([z['ns_'+key+'_'+typ] for key in g]) if g else np.zeros(n)
        w=union('width')
        bank_masks[label]=(w>=1)
        report_banks[label]=dict(groups=len(g),unique_groups=len({tuple(sorted(groups[key])) for key in g}),
            assigned=count(union('assigned')),necessary=count(union('drop')>=.7),full=count(union('full')),
            width=[count(w>=q) for q in (1,4,12)],maximum=int(np.max(w)))
    out['banks']=report_banks
    out['matched']={}
    for bank in ['short','paper','single']:
        aa=bank_masks[bank+('_cpm' if bank!='single' else '_pooled')]
        bb=bank_masks[bank+('_matched' if bank!='single' else '_paired')]
        out['matched'][bank]=dict(both=count(aa&bb),community_only=count(aa&~bb),paired_only=count(~aa&bb),neither=count(~aa&~bb),
              paired_delta=ci(world(bb.astype(float)-aa).mean(1)))
    out['span_rows']=len(spans)
    return out
def summarize():
    meta=json.loads(Path('banks.json').read_text()); meta['d']=9728
    g=json.loads(Path('graph.json').read_text())
    sets={r:test(r,meta,20261220+i) for i,r in enumerate(('entry','slots'))}
    H1=all(s['paired_gain'][k]['improvement'][0]>.05 for k in ('frequency','pooled','attribution') for s in sets.values()) if g['pooled_used'] else None
    H2=all(s['paired_gain']['signed']['sham_improvement'][0]>0 and s['paired_gain']['signed']['improvement'][0]>=-.01 for s in sets.values())
    H3=all(s['different_four']>=s['n']*.5 for s in sets.values())
    sums={k:sum(s['groups'][k]['full'] for s in sets.values()) for k in meta['groups']}
    H4=max([sums[k] for k in meta['banks']['short_cpm']]+[0])>=.01*1024
    qualified={k:v for k,v in sums.items() if v>=100 and len(meta['groups'][k])==7}
    report=dict(template=sets,plan=dict(H1=H1,H2=H2,H3=H3,H4=H4),qualifying_seven=qualified,
        graph={k:v for k,v in g.items() if k not in ('groups','fixed')},selection=json.loads(Path('selected.json').read_text()), 
        simultaneous_radius=math.sqrt(2*math.log(20/.05)/64))
    Path('results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['plan'],qualified)
    for key,s in sets.items():
        print(key,'clean',s['clean_correct'],'4 distinct',s['different_four'],'ties',s['ties'],'spans',s['span_rows'])
        for k,v in s['methods'].items():
            print(k,v['donor_first'],v['donor_correct'],round(v['mean_worst_tv'],4),round(v['mean_worst_sham'],4),v['first4'])
        for k,v in s['banks'].items():print(k,v['groups'],v['assigned'],v['necessary'],v['full'],v['width'])
if __name__=='__main__':summarize()
