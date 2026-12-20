"""Qwen3-4B causal interventions, native baselines and frozen-key transition head."""
import torch as t, torch.nn.functional as F, numpy as np, time, json, os
from pathlib import Path
from data import make,fields,L
CUTS=[6,12,18,24,30]
def run(tk,model,info,say):
    net=model.model
    encode=lambda s:tk.encode(s,add_special_tokens=False)
    ids=[encode(' '+s) for s in L];assert all(len(a)==1 for a in ids) and len({a[0] for a in ids})==8
    ids=[a[0] for a in ids]
    say('label tokens',ids)
    device='cuda'
    T=lambda a:t.tensor(a,device=device,dtype=t.long)
    ct=T(ids)
    W=model.lm_head.weight[ct].float()
    def decode(h):return h.float()@W.T
    def one(z):
        intro,tables,start,direct,steps=fields(z); toks=encode(intro);pos=[];vals=[]
        for j,line in enumerate(tables):
            u=encode(('\n' if j else '')+line)
            pos.append([len(toks)+k for k,v in enumerate(u) if v in ids])
            vals.append([ids.index(v) for v in u if v in ids])
            assert len(pos[-1])==16 and sorted(vals[-1])==sorted(list(range(8))*2),(line,vals)
            toks+=u
        toks+=encode(start)
        assert toks+encode(direct)==encode(intro+'\n'.join(tables)+start+direct)
        for step in steps:
            for c in [0,7]:assert encode(step+' '+L[c])==encode(step)+[ids[c]]
        return toks,pos,vals,encode(direct),[encode(s) for s in steps]
    def pack(z):
        a=[one(r) for r in z]
        assert len({len(u[0]) for u in a})==1
        return T([u[0] for u in a]),T([u[1] for u in a]),T([u[2] for u in a]),a[0][3],a[0][4]
    def sync():
        t.cuda.synchronize()
        return time.perf_counter()
    # The only token changed by the native patch is the last. Keep the
    # pre-existing cache at all earlier positions. Recompute its own K and V.
    class Prefix:
        def __init__(self,cache,reps):self.c=cache;self.reps=reps
        def update(self,k,v,i,*args):
            K,V=self.c[i]
            def join(p,q):return t.cat([p[:,:,:-1,:].repeat(self.reps,1,1,1),q],dim=2)
            return join(K,k),join(V,v)
    def replay(cache,states,cut,flip):
        B=states[cut].shape[0]
        idx=t.cat([t.arange(B,device=device)^f for f in flip])
        h=states[cut][idx,None,:]
        p=T([cache.get_seq_length()-1])
        pe=net.rotary_emb(h,p[None])
        prefix=Prefix(cache,len(flip))
        for i in range(cut,len(net.layers)):
            h=net.layers[i](h,position_embeddings=pe,position_ids=p[None],cache_position=p,attention_mask=None,past_key_values=prefix,use_cache=True)
        return decode(net.norm(h[:,0])).reshape(len(flip),B,8)
    def features(rows,train=False,patch=False):
        out={}; timings={};batch=16 if train else 8
        def put(k,v):out.setdefault(k,[]).append(v.detach().cpu())
        def span(k,t0):timings[k]=timings.get(k,0)+sync()-t0
        for i in range(0,len(rows),batch):
            z=rows[i:i+batch]
            toks,pos,vals,direct,steps=pack(z);b,n=toks.shape
            ar=t.arange(b,device=device)
            t0=sync()
            st={}
            def capture(m,args,h):
                st['mem']=h[ar[:,None,None],pos].contiguous()
            hand=net.layers[7].register_forward_hook(capture)
            if train:
                # Prefix is causal. Running only eight blocks gives exactly
                # the same keys used by the readout on longer runs.
                emb=net.embed_tokens(toks)
                cp=t.arange(n,device=device)
                pe=net.rotary_emb(emb,cp[None])
                for layer in net.layers[:8]:
                    emb=layer(emb,position_ids=cp[None],position_embeddings=pe,cache_position=cp,attention_mask=None,use_cache=False)
                del emb
            else:
                # A shared cache for both decoding prompts.
                cache=net(input_ids=toks,use_cache=True).past_key_values
            hand.remove();span('prefix',t0)
            put('mem',st.pop('mem').half());put('val',vals)
            if train:continue
            def hook(j):
                def save(m,args,h):st[j]=h[:,-1].clone()
                return save
            hooks=[net.layers[j-1].register_forward_hook(hook(j)) for j in CUTS] if patch else []
            t0=sync()
            directlog=decode(net(input_ids=T([direct]*b),past_key_values=cache,use_cache=True).last_hidden_state[:,-1])
            span('direct_tail',t0)
            put('direct',directlog)
            for h in hooks:h.remove()
            if patch:
                t0=sync()
                for j in CUTS:
                    put('probe'+str(j),st[j].half())
                    v=replay(cache,st,j,[0,1,2,3])
                    put('cut'+str(j),v.permute(1,0,2))
                span('replay',t0)
            cache.crop(n)
            t0=sync()
            last=None
            for j,step in enumerate(steps):
                inp=T([step]*b)
                if last is not None:inp=t.cat([last[:,None],inp],dim=-1)
                log=decode(net(input_ids=inp,past_key_values=cache,use_cache=True).last_hidden_state[:,-1])
                put('step'+str(j),log);last=ct[log.argmax(-1)]
            span('greedy_tail',t0)
            del cache
            if i%64==0:say('batch',i,'/',len(rows),'prefix',n,'free MiB',int(t.cuda.mem_get_info()[0]/2**20))
        result={k:t.cat(v) for k,v in out.items()}
        result['cost']={**timings,'n':len(rows),'prefix_tokens':n,'direct_tail_tokens':len(direct),'greedy_tail_tokens':sum(map(len,steps))+len(steps)-1}
        return result

    def design(d):
        h=d['mem'].to(device).float()
        # One RMS-normalized key per letter occurrence. A position
        # contributes its observed token as a value, regardless of side.
        h=F.normalize(h,dim=-1)
        return h,F.one_hot(d['val'].to(device),8).float()
    def route(w,h,v,pooled=False):
        b,k,_,_=h.shape
        if pooled:
            h=h.flatten(1,2)[:,None];v=v.flatten(1,2)[:,None]
        att=F.softmax(w@h.transpose(-1,-2),dim=-1)
        return (att@v).expand(b,k,8,8)
    def compose(m):
        y=m[:,0]
        for j in range(1,m.shape[1]):y=y@m[:,j]
        return y
    def fit(d,rows,pooled):
        h,v=design(d)
        y=T([[a[1][a[0][x]] for x in range(8)] for a in [r['maps'] for r in rows]])
        with t.enable_grad():
            rng=t.Generator(device=device).manual_seed(9133)
            w=(t.randn(8,h.size(-1),device=device,generator=rng)*.05).requires_grad_()
            optim=t.optim.AdamW([w],lr=.12,weight_decay=.002)
            for i in range(1200):
                ix=t.randint(len(h),(32,),device=device,generator=rng)
                m=route(w,h[ix],v[ix],pooled)
                p=compose(m).gather(-1,y[ix,:,None])
                loss=-p.clamp_min(1e-10).log().mean()
                optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        say('fit',pooled,loss.item())
        return w.detach().clone()
    def collect(tag):
        rows=list(make(tag));filename=Path('cache_'+tag+'.pt')
        if filename.exists():
            d=t.load(filename,weights_only=True,map_location='cpu')
        else:
            d=features(rows,tag=='train',tag in ['dev','test'])
            t.save(d,filename)
        say(tag,d['cost'])
        return d,rows
    # Fail early on a bad schema. The train and confirmation sets never overlap.
    prior=set()
    for tag in ['train','dev','test','word','deep']:
        for r in make(tag):
            key=tuple(map(tuple,r['maps']));assert key not in prior;prior.add(key);one(r)
    train,rows=collect('train')
    start=sync()
    heads=[fit(train,rows,p) for p in (False,True)]
    info['fit_seconds']=sync()-start
    np.savez('queries.npz',routed=heads[0].cpu().numpy(),pooled=heads[1].cpu().numpy())
    del train
    for tag in ['dev','test','word','deep']:
        d,rows=collect(tag)
        h,v=design(d)
        t0=sync()
        for _ in range(10):m=route(heads[0],h,v);ans=compose(m)
        d['cost']['readout_10']=sync()-t0
        d['route']=m.cpu();d['pool']=route(heads[1],h,v,True).cpu()
        d.pop('mem');d.pop('val')
        info[tag]=d.pop('cost')
        np.savez_compressed(tag+'.npz',**{k:a.float().numpy() for k,a in d.items()})
        Path(tag+'.json').write_text(json.dumps(rows))
        info['peak_gpu_GiB']=t.cuda.max_memory_allocated()/2**30
        Path('timings.json').write_text(json.dumps(info,indent=2))
        say('finished',tag)
    say('DONE')
