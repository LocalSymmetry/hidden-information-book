"""Supplementary checks. Uses the frozen query vectors and model, no optimization."""
import torch as t, torch.nn.functional as F
import numpy as np, random, time, json
from data import fields,L,dest
from pathlib import Path
def run(tk,model,info,say):
    net=model.model
    enc=lambda a:tk.encode(a,add_special_tokens=False)
    ids=[enc(c) for c in L];space=[enc(' '+c) for c in L]
    assert all(len(i)==1 for i in ids+space)
    T=lambda z:t.tensor(z,device='cuda',dtype=t.long)
    ids=[i[0] for i in ids];space=[i[0] for i in space]
    def chat(s):
        ans=tk.apply_chat_template([{'role':'user','content':s}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert enc(ans+'A')==enc(ans)+[ids[0]]
        return enc(ans)
    def read(seq,bare=True,patch=False):
        assert len(set(map(len,seq)))==1
        W=model.lm_head.weight[T(ids if bare else space)].float()
        result=[]
        for i in range(0,len(seq),8):
            tok=T(seq[i:i+8]);ar=t.arange(len(tok),device='cuda')
            outs=[]
            for k in ([-1,0,1,2,3] if patch else [-1]):
                if k>=0:
                    def op(m,args,h):
                        z=h.clone()
                        z[:,-1]=h[ar^k,-1]
                        return z
                    hook=net.layers[29].register_forward_hook(op)
                u=net(input_ids=tok,use_cache=False).last_hidden_state[:,-1]
                if k>=0:hook.remove()
                outs.append(u.float()@W.T)
            result.append(t.stack(outs,dim=1).cpu().numpy())
            if i%64==0:say('full',i,len(seq),bare,patch,len(seq[i]))
        return np.concatenate(result)
    rows=json.loads(Path('test.json').read_text())
    def whole(r):
        intro,tables,start,direct,steps=fields(r)
        return enc(intro+'\n'.join(tables)+start+direct)
    def table(r,j):
        return fields(r)[1][j]
    def ask(r,hop,x):
        a=[table(r,j) for j in hop]
        use='Apply '+('Map 1 and then Map 2' if len(hop)==2 else 'Map '+str(hop[0]+1))+' to '+L[x]+'.'
        return chat('\n'.join(a)+'\n'+use+' Reply with just the resulting capital letter.')
    def split(items,ask,patch):
        first=read([ask(r,[0],r['x']) for r in items])[:,0]
        u=first.argmax(-1);ans={'first':first}
        for flip in ([0,3] if patch else [0]):
            ans['split'+str(flip)]=read([ask(r,[1],u[i^flip]) for i,r in enumerate(items)])[:,0]
        return ans
    ck=Path('chat.npz')
    if not ck.exists():
        raw=read([whole(r) for r in rows],False,True)
        direct=read([ask(r,[0,1],r['x']) for r in rows],True,True)
        np.savez(ck,raw=raw,direct=direct,**split(rows,ask,True))
        say('chat done')
    gen=random.Random(2026122023)
    def perm():return gen.sample(range(8),8)
    ex=[dict(x=gen.randrange(8),maps=[perm(),perm()],order=[perm(),perm()]) for i in range(64)]
    Path('events.json').write_text(json.dumps(ex))
    def story(r,j,rev):
        a=r['maps'][j]
        def item(x):
            y=a[x]
            return (' '+L[y]+' received the parcel from '+L[x]+'.' if rev else ' '+L[x]+' handed the parcel to '+L[y]+'.')
        return 'Round '+str(j+1)+':' + ''.join(item(x) for x in r['order'][j])
    w=t.from_numpy(np.load('queries.npz')['routed']).to('cuda')
    for rev in [0,1]:
        def ask_story(r,hop,x):
            a=[story(r,j,rev) for j in hop]
            return chat('\n'.join(a)+'\nTrack the parcel starting with '+L[x]+' through the round'+('s' if len(a)>1 else '')+' above. Who has it at the end? Reply with just the capital letter.')
        def stories(r):
            tokens=enc('Follow the handoffs in order. Reply with one capital letter.\n')
            pos=[];val=[]
            for j in [0,1]:
                u=enc(('\n' if j else '')+story(r,j,rev))
                pos.append([len(tokens)+z for z,b in enumerate(u) if b in space])
                val.append([space.index(b) for b in u if b in space])
                assert len(val[-1])==16
                tokens+=u
            return tokens,pos,val
        M=[]
        for i in range(0,64,8):
            toks,pos,val=map(T,zip(*[stories(r) for r in ex[i:i+8]]))
            h=net.embed_tokens(toks)
            cp=t.arange(toks.shape[1],device='cuda')
            pe=net.rotary_emb(h,cp[None])
            for layer in net.layers[:8]:
                h=layer(h,position_ids=cp[None],position_embeddings=pe,cache_position=cp,attention_mask=None,use_cache=False)
            mem=F.normalize(h[t.arange(8,device='cuda')[:,None,None],pos].float(),dim=-1)
            M.append(((w@mem.transpose(-1,-2)).softmax(-1)@F.one_hot(val,8).float()).cpu().numpy())
        base=read([ask_story(r,[0,1],r['x']) for r in ex])[:,0]
        np.savez('events%d.npz'%rev,route=np.concatenate(M),direct=base,**split(ex,ask_story,False))
        say('handoff',rev,'done')
    say('FOLLOWUP DONE')
