"""New episodes, distinct from discovery. All four members share only the wording and task."""
import torch as t, torch.nn.functional as F
import numpy as np, random, json
from pathlib import Path
from data import L,dest
def events():
    gen=random.Random(788130)
    def perm():return gen.sample(range(8),8)
    for f in range(2):
        for g in range(4):
            for trial in range(32):
                for z in range(4):
                    yield dict(family=f,grammar=g,trial=trial,role=z,x=gen.randrange(8),maps=[perm(),perm()],order=[perm(),perm()])
def run(tk,model,info,say):
    w=t.from_numpy(np.load('queries.npz')['routed']).to('cuda')
    enc=lambda a:tk.encode(a,add_special_tokens=False)
    ids=[enc(' '+s)[0] for s in L]
    def story(r,j):
        a=r['maps'][j]
        active,reverse=[(' handed the parcel to ',' received the parcel from '),(' sent the parcel to ',' got the parcel from ')][r['family']]
        def item(x):
            y=a[x]
            if (r['grammar']>>(1-j))&1: return ' '+L[y]+reverse+L[x]+'.'
            return ' '+L[x]+active+L[y]+'.'
        return 'Round '+str(j+1)+':' + ''.join(item(x) for x in r['order'][j])
    def pack(r):
        tokens=enc('Follow the handoffs in order. Reply with one capital letter.\n')
        pos=[];val=[]
        for j in (0,1):
            u=enc(('\n' if j else '')+story(r,j))
            pos.append([len(tokens)+z for z,b in enumerate(u) if b in ids])
            val.append([ids.index(b) for b in u if b in ids])
            assert len(val[-1])==16 and sorted(val[-1])==sorted(list(range(8))*2)
            tokens+=u
        return tokens,pos,val
    def make(ex):
        M=[]
        for i in range(0,len(ex),16):
            T=lambda z:t.tensor(z,device='cuda',dtype=t.long)
            toks,pos,val=map(T,zip(*[pack(r) for r in ex[i:i+16]]))
            h=model.model(input_ids=toks,use_cache=False,output_hidden_states=True)
            # The model adds a learned final RMSNorm after the last block.
            # Use the saved block output captured by a hook, before that norm.
            mem=F.normalize(st[0][t.arange(len(toks),device='cuda')[:,None,None],pos].float(),dim=-1)
            M.append(((w@mem.transpose(-1,-2)).softmax(-1)@F.one_hot(val,8).float()).cpu().numpy())
            st.clear()
            del h
            if i%128==0:say('events',i)
        return np.concatenate(M)
    st=[]
    def hook(module,args,h):st.append(h)
    capture=model.model.layers[7].register_forward_hook(hook)
    prev=json.loads(Path('events.json').read_text())
    check=make([dict(r,grammar=0,family=0) for r in prev[:16]])
    ref=np.load('events0.npz')['route'][:16]
    say('duplicate batch check',float(abs(check-ref).max()),int((check.argmax(-1)!=ref.argmax(-1)).sum()))
    data=list(events());M=make(data)
    capture.remove()
    np.savez_compressed('direction.npz',route=M,paths=np.array([dest(r) for r in data]),duplicate=check)
    say('DIRECTION DONE')
