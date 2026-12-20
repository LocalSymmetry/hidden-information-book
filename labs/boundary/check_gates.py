"""Numerical spot checks and interval constants for Gates.md."""
from itertools import product
from math import tanh, cosh, exp, sqrt, erf, log

SIGNS=(-1,1)
def head(s,t,u,v):
    return (exp(s)*u+exp(t)*v)/(exp(s)+exp(t))

def restore(u,v,signs,delta):
    a=.5
    A=tanh(a)
    b=[head(i*a*u,i*a*v,u/1.05,v/1.05)+j*delta for i,j in zip((1,-1),signs)]
    y=1-(b[0]-b[1])*1.05/A
    assert abs(y)<=1.05
    for _ in range(16):
        y=(head(a*y,-a*y,1,-1)+signs[-1]*delta)/A
        assert abs(y)<=1.05
    return y

def checks():
    r=1/16
    assert 2*(2+r)**2*r*r<.54*r
    assert .54+.25+.125<1
    assert (1.5+.1025/2)*.1025**2<.017
    assert 40*1.01/(1+15*.99**2)**1.5<.7
    assert (tanh(1.6)-.01)/tanh(2)-.01>.9
    assert 1.01/tanh(2)+.01<1.1
    for x in range(-15,16):
        for gate in (lambda y:y/(1+exp(-y)),lambda y:y*(1+erf(y/sqrt(2)))/2):
            assert abs(gate(x)-gate(-x)-x)<1e-12
    A=tanh(.5)
    assert exp(1.05)<3 and .5/(A*cosh(.475)**2)<.88
    assert (.01*2.02+2.1e-4)/A<.045
    assert .88*.05+1e-4/A<.05
    bound=.88**16*.045+1e-4/(.12*A)
    assert bound<.01
    worst=0
    for x,y in product(SIGNS,repeat=2):
        assert abs(restore(x,y,(0,0,0),0)-x*y)<1e-12
        for du,dv in product(range(-10,11),repeat=2):
            u=x+du/1000
            v=y+dv/1000
            q=(u+v)/2
            for xi in (0,1e-6,.01,1.5):
                z=sqrt(15*(1+2*xi))*q
                h=sqrt((1+2*xi)/2)/sqrt((1+z*z)/2+xi)
                assert abs(-1+(8/3)*(1-h)-x*y)+.002<=.01
            # Monotone restoration makes each endpoint reachable by constant extreme errors.
            for signs in product(SIGNS,repeat=3):
                err=abs(restore(u,v,signs,1e-4)-x*y)
                assert err<bound
                worst=max(worst,err)
    print("16-stage restoration. Interval bound",bound,"grid maximum",worst)

def mark(stages,initial,ratio,delta):
    changed=set(initial)
    for receivers in stages:
        old=changed.copy()
        for new,heads in receivers.items():
            for slots in heads:
                r=sum(s in old for s in slots)
                if r*ratio/(len(slots)-r+r*ratio)>delta:
                    changed.add(new)
    return changed

def routing():
    # Equality at the communication threshold. One changed slot and equal
    # unchanged mass, changed values opposite, scores at the allowed extremes.
    for n in (2,8,32,30000):
        p=3/(n-1+3)
        h1=head(log(3),log(n-1),1,0)
        h2=head(log(3),log(n-1),-1,0)
        assert abs(h1-h2-2*p)<1e-12
    dense={j:[range(32)] for j in range(32)}
    assert mark([dense]*64,{0},3,.09)=={0}
    assert len(mark([dense],{0},3,.08))==32
    tree=[{4:[[0,1]],5:[[2,3]]},{6:[[4,5]]}]
    assert 6 in mark(tree,{0},3,.09)
    assert 6 not in mark(reversed(tree),{0},3,.09)
    # Repeating the changed slot can defeat the distinct-slot threshold.
    assert 1 in mark([{1:[[0,0]+list(range(1,31))]}],{0},3,.09)
    print("route checks passed")

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    checks()
    routing()
