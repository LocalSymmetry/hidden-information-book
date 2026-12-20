"""Chapter 14. Learn an ink decision and protect old conditional digits.

Pass the scikit-learn digits.csv.gz documented in README.md. CPU, NumPy.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json

from digits_readouts import fit, forward, softmax  # also sets CPU thread counts
import numpy as np

EVEN, ODD = np.arange(0, 10, 2), np.arange(1, 10, 2)


def gate_fit(h, y, offset, steps=150):
    """Binary full-batch Adam. The returned coefficients include the bias."""
    h = np.column_stack((h, np.ones(len(h))))
    w = np.zeros(h.shape[1])
    m, v = np.zeros_like(w), np.zeros_like(w)
    for i in range(1,steps+1):
        pred = np.exp(-np.logaddexp(0.,-(h@w+offset)))
        g = h.T@(pred-y)/len(y)
        m, v = .9*m+.1*g, .999*v+.001*g*g
        w -= .01*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1.e-8)
    return w


def inside(z):
    ans = np.empty_like(z)
    for j in (EVEN, ODD):
        ans[:,j] = softmax(z[:,j])
    return ans


def mass(odd):
    return np.where(np.arange(10)%2, odd[:,None], 1-odd[:,None])


def group_log_odds(z):
    return np.logaddexp.reduce(z[:,ODD],axis=1)-np.logaddexp.reduce(z[:,EVEN],axis=1)


def evaluate(p, base, digit, high):
    assert np.all(p>0) and np.allclose(p.sum(1),1)
    odd = p[:,ODD].sum(1)
    n = len(p)
    correct = np.zeros(n, bool)
    keep, drift = [], []
    for j in (EVEN, ODD):
        s = p[:,j]
        unique = (s==s.max(1,keepdims=True)).sum(1)==1
        guess = s.argmax(1)
        old = base[:,j]
        assert np.all((old==old.max(1,keepdims=True)).sum(1)==1)
        keep.extend(unique & (guess==old.argmax(1)))
        correct |= unique & (digit==j[guess])
        drift.append(np.abs(s/s.sum(1,keepdims=True)-old/old.sum(1,keepdims=True)).max())
    return dict(ink=float(((odd>.5)==high).mean()),
                nll=float(-np.log(np.where(high,odd,p[:,EVEN].sum(1))).mean()),
                retained=float(np.mean(keep)), conditional=float(correct.mean()),
                digit=float(((p.argmax(1)==digit)&((p==p.max(1,keepdims=True)).sum(1)==1)).mean()),
                drift=float(max(drift)))


def audit(p,base):
    """First-place costs for all changed groups on each test example."""
    def kl(a,b):
        return np.sum(a*(np.log(a)-np.log(b)),axis=1)
    f, deficit = np.zeros(len(p)), np.zeros(len(p))
    for j in (EVEN,ODD):
        order = np.argsort(-base[:,j],axis=1)
        a,b = j[order[:,0]], j[order[:,1]]
        n = np.arange(len(p))
        x,y = base[n,a], base[n,b]
        rivals = p[n[:,None],j[order[:,1:]]]
        lost = rivals.max(axis=1)>=p[n,a]
        f += lost*(x*np.log(2*x/(x+y))+y*np.log(2*y/(x+y)))
        deficit += lost*(np.sqrt(x)-np.sqrt(y))**2
    direct, reverse = kl(base,p), kl(p,base)
    assert np.all(direct+1.e-9>=f) and np.all(reverse+1.e-9>=-np.log1p(-deficit))
    return dict(forward=float(direct.mean()),reverse=float(reverse.mean()))


def gate_masses(score):
    odd = np.arange(10)%2
    signed = np.where(odd,score[:,None],-score[:,None])
    return np.exp(-np.logaddexp(0.,-signed))


def follow_up(X,V,h,hv,zv,target,test,t,reference):
    xc, hc = X-X.mean(0), h-h.mean(0)
    vc, tc = V-X.mean(0), hv-h.mean(0)
    proj = np.linalg.qr(np.random.default_rng(675).normal(size=(64,32)))[0]
    scale = X.sum(1).std()
    taps = {"raw":(X,V),"centered_raw":(xc,vc),"centered_hidden":(hc,tc),
            "duplicated":(np.tile(hc,(1,2)),np.tile(tc,(1,2))),
            "projection":(xc@proj,vc@proj),
            "known_sum":(xc.sum(1,keepdims=True)/scale, vc.sum(1,keepdims=True)/scale),
            "long_hidden":(h,hv)}
    out = {}
    for key,(x,v) in taps.items():
        w = gate_fit(x,target,0.,1500 if key=="long_hidden" else 150)
        scores = v@w[:-1]+w[-1]
        pred = scores>0
        p = gate_masses(scores)*inside(zv)
        out[key] = dict(ink=float((pred==test).mean()),
                        nll=float(np.mean(np.logaddexp(0.,np.where(test,-scores,scores)))))
        # Only recover from new probabilities and one saved old mass.
        saved = reference[:,ODD].sum(1)
        recovered = np.empty_like(p)
        for j,amt in [(ODD,saved),(EVEN,1-saved)]:
            recovered[:,j] = p[:,j]/p[:,j].sum(1,keepdims=True)*amt[:,None]
        err = float(np.abs(recovered-reference).max())
        assert err<1.e-10
        np.testing.assert_array_equal(recovered.argmax(1),reference.argmax(1))
        out[key]["recovery_error"] = err
    return out


def trial(seed, X, y, V, t, high, test):
    rng = np.random.default_rng(seed)
    init = [rng.normal(size=(64,32))/8,np.zeros(32),
            rng.normal(size=(32,10))/np.sqrt(32),np.zeros(10)]
    original = fit(X,np.eye(10)[y],init,200,.02)
    h,z = forward(X,original)
    hv,zv = forward(V,original)
    reference = softmax(zv)
    target = .02+.96*high
    rows = {}
    def add(key,p):
        rows[key] = evaluate(p,reference,t,test)
        rows[key].update(audit(p,reference))
    add("base",reference)
    for name,frozen,cond in [("full",False,.2), ("head",True,.2), ("teacher",True,inside(z))]:
        new = fit(X,mass(target)*cond,original,150,.01,frozen=frozen)
        add(name,softmax(forward(V,new)[1]))
    for key,offset,test_offset in [("tilt",group_log_odds(z),group_log_odds(zv)), ("gate",0.,0.)]:
        w = gate_fit(h,target,offset)
        score = hv@w[:-1]+w[-1]+test_offset
        output = gate_masses(score)
        paired = output*inside(zv)
        add(key,paired)
        if key=="gate":
            uniform = output/5
            rate = np.array([test[t==j].mean() for j in range(10)])
            null = np.where(score>0,rate[t],1-rate[t]).mean()
            np.testing.assert_allclose(uniform[:,ODD].sum(1),paired[:,ODD].sum(1),atol=1.e-12,rtol=0)
            add("uniform",uniform)
        assert rows[key]["retained"]==1 and rows[key]["drift"]<1.e-10
    follow = follow_up(X,V,h,hv,zv,target,test,t,reference)
    follow["within_digit_null"] = dict(ink=float(null))
    return rows,follow


def run(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != "09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22":
        raise ValueError("Expected the documented scikit-learn file")
    with gzip.open(path,"rt") as f:
        data = np.loadtxt(f, delimiter=",")
    data = data[np.random.default_rng(20261219).permutation(len(data))]
    x, y = data[:,:64]/16, data[:,64].astype(int)
    ink = data[:,:64].sum(1)
    threshold = np.median(ink[:1200])
    high = ink>threshold
    rows = [trial(i,x[:1200],y[:1200],x[1200:],y[1200:],high[:1200],high[1200:]) for i in range(10)]
    rows, follow = zip(*rows)
    summary = {k:{m:float(np.median([r[k][m] for r in rows])) for m in rows[0][k]} for k in rows[0]}
    # The raw rule is the task definition and is allowed to see the pixels.
    overview = dict(threshold=float(threshold),n_high_test=int(high[1200:].sum()),
                    raw_rule=float(np.mean((x[1200:].sum(1)*16>threshold)==high[1200:])),
                    follow_up={k:{m:float(np.median([r[k][m] for r in follow])) for m in follow[0][k]} for k in follow[0]},
                    max_recovery_error=max(v["recovery_error"] for r in follow for v in r.values() if "recovery_error" in v),
                    median=summary,gate_gap=summary["gate"]["ink"]-summary["full"]["ink"],
                    max_gate_drift=max(r["gate"]["drift"] for r in rows))
    print(json.dumps(overview,indent=2))
    return {"summary":overview,"seeds":rows,"follow_up_seeds":follow,"numpy":np.__version__}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("digits",type=Path)
    parser.add_argument("--json",type=Path)
    args = parser.parse_args()
    result = run(args.digits)
    if args.json:
        args.json.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
