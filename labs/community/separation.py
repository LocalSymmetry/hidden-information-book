"""A fixed group's deletions cannot in general predict a transplant. Standard Python."""
from itertools import product
from math import exp,log

def reader(x,h,mode):
    s=sum(h)/len(h)
    z=s if mode=='copy' else x*abs(s)
    return (6*z,0,-6*z)

def probs(a):
    w=list(map(exp,a))
    return tuple(i/sum(w) for i in w)

def kl(p,q):
    return sum(i*log(i/j) for i,j in zip(p,q))

def main():
    for x in (-1,1):
        for weights in product((0,.25,.5,.75,1),repeat=2):
            h=tuple(x*w for w in weights)
            assert reader(x,h,'copy')==reader(x,h,'gate')
        clean=reader(x,[x,x],'gate')
        assert reader(x,[-x,-x],'gate')==clean
        assert reader(x,[-x,-x],'copy')==clean[::-1]
        p=probs(clean)
        loss=kl(p,probs(reader(x,[0,0],'gate')))
        assert loss>.7 and kl(p,p)==0
        # Put a piecewise-linear bump around a missing state of the reader.
        seen=[(c,a*c,b*c) for c in (-1,1) for a,b in product((0,1),repeat=2)]
        v=(x,-x,-x)
        d=lambda u:sum(abs(i-j) for i,j in zip(u,v))
        radius=min(map(d,seen))/2
        bump=lambda u:max(0,1-d(u)/radius)
        assert bump(v)==1 and all(bump(u)==0 for u in seen)
    print('Both signs and 25 attenuation masks per sign checked. Deletion KL',loss)

if __name__=='__main__':main()
