import numpy as np, json
def invert(m):
    v=m.swapaxes(-1,-2)
    return v/v.sum(-1,keepdims=True)
def orient(p,k):
    return np.stack([p[:,j] if not (k>>(1-j))&1 else invert(p[:,j]) for j in (0,1)],axis=1)
def analyze(data):
    m=data['route'].astype(float); path=data['paths']
    x,u,y=path.T
    candidates=np.stack([(z[:,0]@z[:,1])[np.arange(len(x)),x] for z in [orient(m,i) for i in range(4)]],axis=1)
    p=candidates.reshape(-1,4,4,8); target=y.reshape(-1,4)
    idx=np.arange(len(p))
    query=target[:,3]
    grammar=np.tile(np.repeat(np.arange(4),32),2)
    def choose(n):
        # No query target enters this likelihood.
        return np.log(np.take_along_axis(p[:,:n],target[:,:n,None,None],axis=3).clip(1e-30)).sum(1)[:,:,0].argmax(1)
    choices={'fixed':np.zeros_like(query),'one':choose(1),'three':choose(3),'supplied':grammar}
    correct={k:p[idx,3,v].argmax(-1)==query for k,v in choices.items()}
    out={}
    for j,name in enumerate(('handed','sent')):
        sel=slice(128*j,128*(j+1))
        z=correct['three'][sel].astype(float)-correct['fixed'][sel]
        # stratified re-sampling within orientation
        rng=np.random.default_rng(225)
        sample=np.mean([g[rng.integers(32,size=(20000,32))].mean(1) for g in z.reshape(4,32)],0)
        out[name]=dict(correct={k:int(h[sel].sum()) for k,h in correct.items()},
                  by_pair={k:v[sel].reshape(4,32).sum(1).tolist() for k,v in correct.items()},
                  orientation_match={k:int((v[sel]==grammar[sel]).sum()) for k,v in choices.items()},
                  n=128,delta=[float(z.mean()),*np.quantile(sample,[.025,.975]).tolist()])
    return out
if __name__=='__main__':
    out=analyze(np.load('direction.npz'))
    print(out)
    open('direction_scores.json','w').write(json.dumps(out,indent=1))
