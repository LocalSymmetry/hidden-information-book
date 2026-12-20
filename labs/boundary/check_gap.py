"""Numerical illustrations of the constructive sweep. Requires NumPy only."""
import numpy as np
from itertools import combinations, product


def act(t,i,a):
    return np.moveaxis(np.tensordot(a,t,axes=([1],[i])),0,i)


def check(t,edges):
    t = t/np.linalg.norm(t)
    d = t.ndim
    lap = np.zeros((d,d))
    for i,j in edges:
        lap[i,i] += 1
        lap[j,j] += 1
        lap[i,j] -= 1
        lap[j,i] -= 1
    inv = np.linalg.pinv(lap)
    r = max(inv[i,i]+inv[j,j]-2*inv[i,j] for i,j in combinations(range(d),2))
    k = max(sum(bits[i]!=bits[j] for i,j in edges) for bits in product([0,1],repeat=d))
    basis = []
    for i,b in enumerate(t.shape):
        for h in range(b):
            for l in range(h,b):
                a = np.zeros((b,b))
                a[h,l] = a[l,h] = 1
                basis.append((i,a))
    # Form the energy and pooled inner product in a basis of local actions.
    # Here we expand tiny examples as an independent reference.
    images = np.stack([act(t,i,a).ravel() for i,a in basis],axis=1)
    sites = np.array([i for i,a in basis])
    gram = images.T@images
    energy = gram*lap[sites[:,None], sites[None,:]]
    inner = gram*(sites[:,None]==sites[None,:])/d
    ident = np.array([np.trace(a) for i,a in basis])
    # Remove the common scalar in the pooled metric.
    l = np.linalg.cholesky(inner)
    w = np.linalg.inv(l.T)
    q = np.linalg.qr((l.T@ident)[:,None],mode='complete')[0][:,1:]
    z = w@q
    vals,vecs = np.linalg.eigh(z.T@energy@z)
    lam = max(0,vals[0])
    actions = [np.zeros((b,b)) for b in t.shape]
    for v,(i,a) in zip(z@vecs[:,0],basis):
        actions[i] += v*a
    marks = [np.linalg.eigh(a) for a in actions]
    vals,weights = [],[]
    for i,(x,u) in enumerate(marks):
        vals.extend(list(x))
        weights.extend(np.sum(np.moveaxis(act(t,i,u.T),i,0).reshape(len(x),-1)**2,axis=1)/d)
    vals,weights = np.array(vals),np.array(weights)
    order = np.argsort(vals)
    median = vals[order[np.searchsorted(np.cumsum(weights[order]),0.5)]]
    candidates = []
    # Evaluate both choices of sign at all distinct positive thresholds.
    for sign in (1,-1):
        h = sign*(vals-median)
        for level in np.unique(h[h>0]):
            mu = np.sum(weights[h>=level])
            if not (0<mu<=.5+1e-10):
                continue
            t1,t0 = t,t
            for i,(x,u) in enumerate(marks):
                proj = (u*(sign*(x-median)>=level))@u.T
                t1 = act(t1,i,proj)
                t0 = act(t0,i,np.eye(u.shape[0])-proj)
            a,b = np.sum(t1*t1),np.sum(t0*t0)
            delta = np.sum((t-t1-t0)**2)
            assert abs(a+b+delta-1)<1e-8
            assert k*delta+1e-8 >= lam*mu*(1-mu)
            candidates.append((delta/mu,mu,a,b))
    ratio,mu,a,b = min(candidates)
    assert ratio <= 2*np.sqrt(r*lam)+r*lam+1e-6
    return lam,ratio,min(a,b)


def main():
    rng = np.random.default_rng(39)
    for d in (3,4,5):
        edges = list(zip(range(d-1),range(1,d)))
        for graph in (edges,edges+[(0,d-1)],list(combinations(range(d),2))):
            for _ in range(8):
                check(rng.normal(size=(2,)*d),graph)
    print('72 seeded comparisons passed on paths, cycles and complete graphs')
    path = [(0,1),(1,2)]
    for eta in (.1,.01,.001):
        t = np.zeros((2,2,2))
        t[0,0,0],t[1,1,1],t[0,0,1] = np.sqrt(1-eta-eta**2),np.sqrt(eta),eta
        lam,ratio,mass = check(t,path)
        print('tiny sector: eta=%g gap=%.6g leakage ratio=%.6g smaller mass=%.6g' %
              (eta,lam,ratio,mass))
        assert 0<lam and mass<=2*eta
    for n in range(2,9):
        # All binary endpoint labelings with both labels at each endpoint.
        sizes = list(range(1,2**n-1))
        cost = min(sum(((x>>i)^(y>>j))&1 for i in range(n)
                       for j in (i,i+1) if j<n) for x in sizes for y in sizes)
        assert cost==1
    print('Path cut minimum agrees with 1/(2N-1) through N=8')


if __name__=='__main__':
    main()
