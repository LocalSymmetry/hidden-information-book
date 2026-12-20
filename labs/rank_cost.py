"""Theorem 14.1. How much divergence buys a loss of rank?

Only standard Python. Input q is positive and normalized. Each request
is (list of distinct label indices in one group, number of rivals).
This is an educational float64 implementation, not interval arithmetic.
"""
from itertools import combinations, product
from math import exp, expm1, fsum, isclose, isfinite, log, log1p
from random import Random


def log_mean(xs):
    return fsum(map(log,xs))/len(xs)


def signed_remainder(x):
    # (1+x) log(1+x) - x. Near zero, use its series to avoid cancellation.
    if abs(x) < .001:
        return fsum((-x)**i/(i*(i-1)) for i in range(2,9))
    if x == -1:  # the true positive ratio rounded to zero
        return 1.
    return (1+x)*log1p(x)-x


def geometric_deficit(xs):
    a = fsum(xs)/len(xs)
    d = [(x-a)/a for x in xs]
    if max(map(abs,d)) < .001:
        # log(A/H) = mean(d - log(1+d)), since mean(d) = 0.
        gap = fsum((-u)**i/i for u in d for i in range(2,9))/len(xs)
        return -fsum(xs)*expm1(-gap)
    return max(0.,fsum(xs)-len(xs)*exp(log_mean(xs)))


def project(q, requests, reverse=False):
    """Return minimum KL, a minimizing distribution and the active pools.

    False minimizes D(q||p), True minimizes D(p||q). Ties count.
    """
    if any(x<=0 or not isfinite(x) for x in q) or not isclose(fsum(q),1.,abs_tol=1e-13,rel_tol=0):
        raise ValueError("Expected positive probabilities summing to one.")
    seen, pools, costs, p = set(), [], [], list(q)
    for group,k in requests:
        if (not isinstance(k,int) or not 1<=k<len(group) or len(set(group))!=len(group)
            or seen.intersection(group) or any(i<0 or i>=len(q) for i in group)):
            raise ValueError("Check the group indices, disjointness and ranks.")
        seen.update(group)
        s = sorted(group,key=q.__getitem__,reverse=True)
        if q[s[0]]==q[s[1]]:
            raise ValueError("The old winner must be unique.")
        pool = [s[0],s[k]]
        value = log if reverse else float
        # Start at the weakest required rival and move toward stronger ones.
        total = fsum(value(q[i]) for i in pool)
        for i in reversed(s[1:k]):
            if value(q[i]) >= total/len(pool):
                break
            pool.append(i)
            total += value(q[i])
        xs = [q[i] for i in pool]
        if reverse:
            mean = exp(log_mean(xs))
            costs.append(geometric_deficit(xs))
        else:
            mean = fsum(xs)/len(xs)
            costs.append(mean*fsum(signed_remainder((x-mean)/mean) for x in xs))
        for i in pool:
            p[i] = mean
        pools.append(pool)
    cost = fsum(costs)
    if reverse:
        z = fsum(p)
        p = [u/z for u in p]
        cost = -log1p(-cost) if cost<.5 else -log(z)
    return cost,p,pools


def feasible(p,q,requests):
    for group,k in requests:
        a = max(group,key=q.__getitem__)
        if sum(p[i]>=p[a] for i in group if i!=a)<k:
            return False
    return True


def exhaustive(q, requests, reverse):
    """Small-case cross-check without assuming which challengers or ties win."""
    choices = []
    for group,k in requests:
        a = max(group,key=q.__getitem__)
        options = set()
        for rivals in combinations([i for i in group if i!=a],k):
            for size in range(1,k+1):
                for subset in combinations(rivals,size):
                    options.add((a,)+subset)
        choices.append(sorted(options))
    best = float("inf")
    for pools in product(*choices):
        r = list(q)
        for pool in pools:
            xs = [q[i] for i in pool]
            w = exp(log_mean(xs)) if reverse else fsum(xs)/len(xs)
            for i in pool:
                r[i] = w
        p = [x/fsum(r) for x in r]
        if feasible(p,q,requests):
            u,v = (p,q) if reverse else (q,p)
            best = min(best,fsum(a*log(a/b) for a,b in zip(u,v)))
    return best


def test():
    rng = Random(1287)
    count = 0
    for _ in range(64):
        x = [rng.expovariate(1) for i in range(6)]
        q = [v/fsum(x) for v in x]
        for k in (1,2,3):
            pair = [(list(range(4)),k),([4,5],1)]
            for requests in (pair,pair[:1]):
                for reverse in (True,False):
                    cost,p,_ = project(q,requests,reverse)
                    assert feasible(p,q,requests) and abs(fsum(p)-1)<1.e-12
                    assert abs(cost-exhaustive(q,requests,reverse))<1.e-9
                    count += 1
        for reverse in (True,False):
            one = [([4,5],1)]
            assert abs(project(q,one,reverse)[0]-exhaustive(q,one,reverse))<1.e-9
            count += 1
    req = [([0,1,2],2)]
    for rev,expected in [(False,[1/3]*3),(True,[.3,.4,.3])]:
        q = [9/14,4/14,1/14]
        c,p,pools = project(q,req,rev)
        assert max(abs(a-b) for a,b in zip(p,expected)) < 1.e-12
        q = [.6,.2,.2]
        assert abs(project(q,req,rev)[0]-exhaustive(q,req,rev))<1.e-9
        c,_,_ = project([.5+2**-30,.5-2**-30],[([0,1],1)],rev)
        assert abs(c/2**-59-1)<1.e-7
    print(count,"comparisons passed, including both directions. Boundary examples passed.")


if __name__=="__main__":
    test()
