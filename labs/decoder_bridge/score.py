import numpy as np, json,csv,sys,os
from pathlib import Path
from data import fields,L,dest
from functools import reduce
os.chdir(Path(__file__).resolve().parent)
cuts=(6,12,18,24,30)
def arr(name):
    d=np.load(name+'.npz')
    rows=json.loads(Path(name+'.json').read_text())
    return d,rows,np.array([dest(z) for z in rows])
def pc(v):return float(np.mean(v))
def arg(a):return a.argmax(-1)
def boot(v,unit=4):
    z=np.asarray(v,dtype=float).reshape(-1,unit).mean(-1)
    ii=np.random.default_rng(224).integers(len(z),size=(20000,len(z)))
    lo,hi=np.quantile(z[ii].mean(axis=1),[.025,.975])
    return [pc(z),float(lo),float(hi)]
def delta(a,b,unit=4):
    return dict(diff_ci=boot(a.astype(float)-b,unit),new=int((a&~b).sum()),lost=int((~a&b).sum()))
def ridge(X,Y,U):
    X=X.astype(float);U=U.astype(float);mu=X.mean(axis=0);X-=mu;U-=mu
    K=X@X.T;y=np.eye(8)[Y];b=y.mean(0)
    return arg(U@X.T@np.linalg.solve(K+.05*K.trace()/len(K)*np.eye(len(K)),y-b)+b)
def route(m,x):
    row=np.arange(len(x));q=np.eye(8)[x]
    for j in range(m.shape[1]):q=np.einsum('bi,bij->bj',q,m[:,j])
    return arg(q)
def assess(name,dev=None):
    d,rows,path=arr(name);N=len(rows);ar=np.arange(N)
    x=path[:,0];u=path[:,1];y=path[:,-1];k=path.shape[1]-1
    unit=4 if name in ('dev','test') else 1
    m=d['route'].astype(float)
    assert m.min()>=0 and np.max(abs(m.sum(-1)-1))<1e-5
    direct=arg(d['direct']);greedy=arg(d['step'+str(k-1)])
    state=m[ar,0,x];sym=arg(state)
    hard=x.copy()
    for j in range(k):hard=arg(m[ar,j,hard])
    swapped=m.copy();swapped[:,0]=np.roll(swapped[:,0],1,axis=2)
    full=reduce(np.matmul,m.transpose(1,0,2,3))
    graph=np.array([r['maps'] for r in rows])
    exact=np.arange(8)[None,:].repeat(N,axis=0);p=np.ones_like(exact,float)
    for j in range(k):
        nxt=graph[ar[:,None],j,exact]
        p*=m[ar[:,None],j,exact,nxt]
        exact=nxt
    assert np.array_equal(exact[ar,x],y)
    assert np.all(full[ar[:,None],np.arange(8),exact]+1e-7>=p)
    assert np.all((arg(full)==exact)|(p<=.5))
    compressed=(arg(m[:,0])//2)*2;post=reduce(np.matmul,m[:,1:].transpose(1,0,2,3))
    restricted=arg(post[ar[:,None],compressed])
    assert ((restricted==exact).sum(1)<=4).all()
    preds={'direct':direct,'trace':greedy,'pooled':route(d['pool'],x),'routed':arg(full[ar,x]),'hard':hard,'shifted':route(swapped,x),'force_correct_first':arg(post[ar,u]),'symbolic':exact[ar,x]}
    hit={a:b==y for a,b in preds.items()}
    out={'N':N,'families':N//unit,'scores':{a:boot(b,unit) for a,b in hit.items()},
        'correct':{a:int(b.sum()) for a,b in hit.items()},
        'comparisons':{a:delta(hit['routed'],hit[a],unit) for a in ['direct','trace','pooled']},
        'first_hop':[pc(sym==u),pc(arg(d['step0'])==u)],
        'sweep':dict(accuracy=pc(arg(full)==exact),compressed=pc(restricted==exact),certified=pc(p>.5),count=N*8,correct=int((arg(full)==exact).sum()),certified_n=int((p>.5).sum()),four_correct=int((restricted==exact).sum())),
        'table_accuracy':[pc(arg(m[:,j])==graph[:,j]) for j in range(k)]}
    dots={}
    if unit==4:
        assert all(len(set(t))==4 for t in y.reshape(-1,4))
        out['cuts']={}
        for j in cuts:
            v=d['cut'+str(j)];pred=arg(v)
            same,b,a,diag=pred.T
            right=(same==y)&(same[ar^3]==y[ar^3])&(same==direct)&(same[ar^3]==direct[ar^3])
            stable=direct==same
            counts=[int((diag==y[ar^h]).sum()) for h in [2,3,0,1]]
            cross=diag==y[ar^2]
            z={'counts':counts+[N-sum(counts)],'cross':boot(cross),'id_match':pc(stable),'both_correct_stable_n':int(right.sum()),
                'id_max_abs_logit_delta':float(abs(v[:,0]-d['direct']).max()),'cross_stable':pc(cross[stable]) if stable.any() else None,
                'cross_both_correct_stable':pc(cross[right]) if right.any() else None,
                'B_preserve':pc(b==y),'A_switch':pc(a==y[ar^2]),'all4':pc(cross.reshape(-1,4).all(1)),
                'cross_vs_unchanged':delta(cross,same==y[ar^2]),'baseline_cross_n':int((same==y[ar^2]).sum())}
            z['passes']=bool(z['cross'][0]>.6 and z['cross'][0]-max(counts[1:3])/N>=.2 and min(z['B_preserve'],z['A_switch'])>=.6)
            dots[j]=diag
            if dev:
                q,_,pp=dev
                probe=ridge(q['probe'+str(j)],pp[:,1],d['probe'+str(j)])
                z['probe']=boot(probe==u)
            out['cuts'][str(j)]=z
        for f,n in [(0,'identity'),(1,'change_B'),(2,'change_A'),(3,'diagonal')]:
            recombined=arg(np.einsum('bi,bij->bj',state[ar^f],post))
            out['route_'+n]=boot(recombined==y[ar^(f&2)])
            if f==3:preds['explicit_cross']=recombined
        out['explicit_flip']=pc(preds['explicit_cross']!=preds['routed'])
        out['explicit_cross_all4']=pc((preds['explicit_cross']==y[ar^2]).reshape(-1,4).all(1))
    return out,rows,path,preds,dots,sym
def run():
    dev=arr('dev');a=assess('dev')[0]
    selected=max(cuts,key=lambda j:a['cuts'][str(j)]['cross'][0])
    print('Discovery',[(j,a['cuts'][str(j)]['counts']) for j in cuts],'choice',selected)
    res={'dev':a,'selected':selected}
    data=[]
    for name in ['test','word','deep']:
        if not Path(name+'.json').exists():continue
        out,rows,path,preds,dots,sym=assess(name,dev)
        print(name,out['correct'],out['sweep'])
        res[name]=out
        if name=='test':
            print('native',out['cuts'][str(selected)],'explicit',out['route_diagonal'])
            for i,r in enumerate(rows):
                data.append(dict(group=r['id'],corner=r['world'],maps=r['maps'],order=r['order'],x=r['x'],truth=r['path'],native=int(preds['direct'][i]),trace=int(preds['trace'][i]),pointer=int(preds['routed'][i]),middle=int(sym[i]),expected_cross=int(path[i^2,-1]),native_cross=[int(dots[j][i]) for j in cuts],pointer_cross=int(preds['explicit_cross'][i])))
    Path('scores.json').write_text(json.dumps(res,indent=1))
    Path('worlds.json').write_text(json.dumps(data))
if __name__=='__main__':run()
