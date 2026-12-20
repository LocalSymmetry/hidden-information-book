"""Compute scores on clean final positions. Intervene using the identical cached tail."""
import json,os,time,sys
from pathlib import Path
import torch as t
import numpy as np
from worlds import make

LO,HI,D=20,34,9728
K=128
def batches(worlds,split,n=4):
    w=[a for a in worlds if a['split']==split]
    for f in sorted({x['family'] for x in w}):
        u=[a for a in w if a['family']==f]
        for i in range(0,len(u),n):
            y=u[i:i+n]
            yield y,t.tensor([r for a in y for r in a['tokens']],device='cuda',dtype=t.long)

def tvlog(lp,lq):
    return .5*(lp.exp()-lq.exp()).abs().sum(-1)

class Prefix:
    def __init__(self,kv):
        self.kv=kv
    def update(self,k,v,i,*args,**kwargs):
        old=self.kv.layers[i]
        return tuple(t.cat((a,b),dim=2) for a,b in ((old.keys,k),(old.values,v)))

class Tail:
    def __init__(self,model,x):
        self.model=model
        self.net=net=model.model
        self.ix=t.arange(len(x),device=x.device)
        self.donor=self.ix^3
        self.sham=self.ix^5
        self.capture=False
        self.refs=[]
        self.handles=[]
        self.override=None
        self.tracked=[]
        with t.no_grad():
            c=net(input_ids=x[:,:-1],use_cache=True).past_key_values
            self.prefix=Prefix(c)
            self.pos=x.new_tensor([[x.shape[1]-1]])
            h=net.embed_tokens(x[:,-1:])
            self.pe=net.rotary_emb(h,self.pos)
            for i in range(LO):h=self.layer(i,h)
            self.h=h.detach()
            for i in range(LO,HI):
                self.handles.append(net.layers[i].mlp.down_proj.register_forward_pre_hook(self.hook(i-LO)))
    def layer(self,i,h):
        y=self.net.layers[i](h,attention_mask=None,position_ids=self.pos,past_key_values=self.prefix,
                              use_cache=True,position_embeddings=self.pe)
        return y if isinstance(y,t.Tensor) else y[0]
    def hook(self,l):
        def get(_,a):
            if self.capture:
                self.refs.append(a[0])
            elif self.override is not None:
                return (self.override(l,a[0]),)
        return get
    def step(self,override=None):
        self.override=override
        h=self.h
        for i in range(LO,len(self.net.layers)):h=self.layer(i,h)
        return self.model.lm_head(self.net.norm(h)[:,0]).float()
    def measure(self):
        self.capture=True
        self.h=self.h.detach().requires_grad_(True)
        with t.enable_grad():
            logits=self.step()
            lp=logits.log_softmax(-1)
            w=logits.argmax(-1)
            l1=lp[self.ix,w].sum()
            l2=(logits[self.ix,w[self.donor]]-logits[self.ix,w]).sum()
            g=t.autograd.grad(l1,self.refs,retain_graph=True)
            a=t.autograd.grad(l2,self.refs)
        self.capture=False
        self.h=self.h.detach()
        self.clean=lp.detach()
        self.win=w
        self.act=t.cat([v.detach() for v in self.refs],dim=1)
        self.refs=[]
        self.attr=(self.act.float()*t.cat(g,dim=1).float()).abs()
        direct=t.cat(a,dim=1).float()
        donor=(self.act[self.donor].float()-self.act.float())*direct
        sham=(self.act[self.sham].float()-self.act.float())*direct
        self.contrast=donor
        self.paired=donor-sham.abs()
        self.top=self.attr.topk(5,dim=-1).indices
    def close(self):
        for h in self.handles:h.remove()
        self.handles=[];self.override=None

def fit(model,worlds,say):
    scores=None
    top=[];win=[];idx=[];checks=[]
    for b,(w,x) in enumerate(batches(worlds,'fit')):
        m=Tail(model,x)
        try:
            m.measure()
            with t.no_grad():
                if b in (0,24):
                    delta=tvlog(m.clean,m.step().log_softmax(-1))
                    assert delta.max()<1e-5,delta.max()
                    full=model.lm_head(model.model(input_ids=x,use_cache=False).last_hidden_state[:,-1]).float().log_softmax(-1)
                    diff=tvlog(m.clean,full)
                    checks.append([delta.max().item(),diff.mean().item(),diff.max().item(),int((full.argmax(-1)==m.win).sum()),len(w)*8])
                out=t.stack([a.sum(0) for a in (m.attr,m.contrast.abs(),m.contrast,m.paired)])
                scores=out if scores is None else scores+out
                top.append(m.top.cpu().numpy().astype(np.int16))
                win.append(m.win.cpu().numpy())
                idx.extend([q['index'] for q in w])
        finally:m.close()
        del m
        if b%8==0:say("discovery batches",b+1,"memory",t.cuda.max_memory_allocated())
    scores=scores.cpu().numpy()
    assert np.isfinite(scores).all()
    np.savez('fit_tmp.npz',top=np.concatenate(top),scores=scores/len(np.concatenate(top)),winner=np.concatenate(win),idx=idx,checks=checks)
    os.replace("fit_tmp.npz","fit.npz")
    say('discovery finished',checks)
def wait(file):
    for _ in range(1200):
        if Path(file).exists():return
        time.sleep(1)
    raise TimeoutError(file)
def run(model,tk,say,args):
    worlds=make(tk)
    say('worlds',len(worlds),sorted({len(w['tokens'][0]) for w in worlds}))
    if '--stage2' not in args:fit(model,worlds,say)
    if '--fit-only' in args:return
    wait('graph.json')
    wait('evaluate.ready')
    from evaluate import evaluate
    evaluate(model,worlds,say)
