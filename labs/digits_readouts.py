"""Reproduce the book's digit-to-parity experiment with NumPy on CPU.

Run python digits_readouts.py /path/to/digits.csv.gz
Data: C. Kaynak and E. Alpaydin, Optical Recognition of Handwritten Digits,
UCI (1998), https://doi.org/10.24432/C50P49 (CC BY 4.0). This experiment
re-splits the 1,797-image copy in scikit-learn, not the full UCI archive.
https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/data/digits.csv.gz
No automatic downloads. Pass --json FILE for all seed-level measurements.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from protected_bank import reliable


def softmax(z):
    p=np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)


def forward(x, params):
    w,b,v,c=params
    h=np.tanh(x@w+b)
    return h,h@v+c


def fit(x, targets, init, steps, lr, frozen=False):
    params=[a.copy() for a in init]
    m=[np.zeros_like(a) for a in init]
    v=[np.zeros_like(a) for a in init]
    for i in range(1,steps+1):
        h,z=forward(x,params)
        e=(softmax(z)-targets)/len(x)
        g=(e@params[2].T)*(1-h*h)
        for j,grad in enumerate([x.T@g,g.sum(0),h.T@e,e.sum(0)]):
            if frozen and j<2:
                continue
            m[j]=.9*m[j]+.1*grad
            v[j]=.999*v[j]+.001*grad**2
            params[j]-=lr*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1.e-8)
    return params


def measure(p,y):
    odd=p[:,1::2].sum(1)
    prob=np.where(y%2==1,odd,1-odd)
    return dict(digit=float(np.mean(p.argmax(1)==y)),
                parity=float(np.mean((odd>.5)==(y%2))),
                parity_nll=float(-np.log(np.maximum(prob,1e-15)).mean()))


def protected(z0, ztest, labels):
    # No mean subtraction. Each old score includes its intercept.
    def scores(z):
        return np.column_stack((z[:,1]-z[:,7],z[:,1]-z[:,9]))
    rms=np.sqrt(np.mean(scores(z0)**2,axis=0))
    train=scores(z0)/rms
    test=scores(ztest)/rms
    # Work in the row span of two example-indexed target vectors.
    basis,r=np.linalg.qr(train/np.sqrt(len(train)))
    f,heads,cost=reliable(r.T[0:1],r.T[1:2])
    scale=np.sqrt(2/cost)
    # Fold the 2x2 transform into the two score weights when deploying.
    transform=np.linalg.solve(r,f.T)*scale
    decoder=np.vstack(heads)/scale
    encoded=test@transform
    err=float(np.abs(encoded@decoder.T-test).max())
    assert abs(np.mean(np.sum((train@transform)**2,axis=1))-2)<1e-8
    assert err<1e-8 and len(f)==2
    gains=np.linalg.norm(decoder,axis=1)
    rows=[]
    for j,other in enumerate([7,9]):
        use=(labels==1)|(labels==other)
        margin=np.where(labels[use]==1,1,-1)*test[use,j]
        rows.append(dict(other=other,count=int(use.sum()),gain=float(gains[j]),
            clean=int(sum(margin>0)),direct=int(sum(margin>.25)),
            shared=int(sum(margin>.25*gains[j]))))
    return dict(unit_gain_energy=cost,max_gain=float(max(gains)),
                max_error=err,rows=rows)


def trial(seed, X, y, V, t):
    rng=np.random.default_rng(seed)
    init=[rng.normal(size=(64,32))/8,np.zeros(32),
          rng.normal(size=(32,10))/np.sqrt(32),np.zeros(10)]
    initial=fit(X,np.eye(10)[y],init,200,.02)
    h0,z0=forward(X,initial)
    hv,zv=forward(V,initial)
    p=softmax(zv)
    out=dict(seed=seed,base=measure(p,t))
    # Added no-training rival. Leave the underlying digit logits intact.
    odd=.02+.96*p[:,1::2].sum(1)
    mapped=np.where(np.arange(10)[None,:]%2==1,odd[:,None],1-odd[:,None])/5
    out["lookup"]=measure(mapped,t)
    del out["lookup"]["digit"]  # The uniform conditional has five-way ties.
    desired=np.where(y[:,None]%2==np.arange(10)[None,:]%2,.98,.02)/5
    for arm in ["full","frozen"]:
        new=fit(X,desired,initial,150,.01,frozen=arm=="frozen")
        h,_=forward(X,new)
        htest,z=forward(V,new)
        reader=np.linalg.lstsq(np.column_stack((h,np.ones(len(h)))),z0,rcond=1e-10)[0]
        old=np.column_stack((htest,np.ones(len(htest))))@reader
        out[arm]=measure(softmax(z),t)
        out[arm]["refit_digit"]=measure(softmax(old),t)["digit"]
        out[arm]["original_head"]=measure(softmax(htest@initial[2]+initial[3]),t)["digit"]
        out[arm]["within_parity_rms"]=float(np.mean([np.mean(
          (z[:,j::2]-z[:,j::2].mean(axis=1,keepdims=True))**2) for j in [0,1]])**.5)
        if arm=="frozen":
            assert np.array_equal(h0,h) and np.array_equal(hv,htest)
            out["protected"]=protected(h@initial[2]+initial[3],htest@initial[2]+initial[3],t)
    return out


def run(path):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!="09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22":
        raise ValueError("Use the documented scikit-learn file. Compressed bytes differ.")
    with gzip.open(path,"rt") as src:
        data=np.loadtxt(src,delimiter=",")
    assert data.shape==(1797,65)
    a=np.random.default_rng(20261219).permutation(len(data))
    x=data[a,:64]/16
    y=data[a,64].astype(int)
    duplicates=len(set(map(tuple,x[:1200])) & set(map(tuple,x[1200:])))
    rows=[trial(i,x[:1200],y[:1200],x[1200:],y[1200:]) for i in range(10)]
    summary={"shared_exact_images":duplicates}
    for arm in ["base","lookup","full","frozen"]:
        summary[arm]={k:float(np.median([r[arm][k] for r in rows])) for k in rows[0][arm]}
    b=[r["protected"] for r in rows]
    summary["max_abs_error"]=max(r["max_error"] for r in b)
    summary["median_gain"]=float(np.median([r["max_gain"] for r in b]))
    summary["median_energy"]=float(np.median([r["unit_gain_energy"] for r in b]))
    summary["pairs_per_seed"]=sum(l["count"] for l in b[0]["rows"])
    for key in ["clean","direct","shared"]:
        summary[key+"_median_count"]=float(np.median([sum(l[key] for l in r["rows"]) for r in b]))
    print(json.dumps(summary,indent=2))
    return {"summary":summary,"seeds":rows,"numpy":np.__version__}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("digits",type=Path)
    p.add_argument("--json",type=Path)
    a=p.parse_args()
    result=run(a.digits)
    if a.json:
        a.json.write_text(json.dumps(result,indent=2),encoding="utf-8")
