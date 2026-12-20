"""Optional separate check on authorized local *base* Llama-3.1-8B weights.

Use python llama_seven.py MODEL_DIR heldout_token_ids.json output.json
Input JSON is an array of arrays of 64 token IDs, no targets. Supply an independent manifest.
This does not download a model. It is not used for the Qwen results.
"""
import json,sys,itertools,os,random
from pathlib import Path
from contextlib import ExitStack
from functools import partial

GROUP=((23,6134),(23,9338),(24,6644),(25,5948),(25,8114),(25,12040),(27,7545))
HUB={23:306,24:5326,27:8140}
LAYERS=sorted(set(l for l,_ in GROUP))
def masks(lo,hi,kind,subset=127):
    # kind is removal, only retained subset plus hubs, or just hubs
    assert 0<=lo<=hi<4 and 0<=subset<=127
    return {l:([i for j,(layer,i) in enumerate(GROUP) if l==layer and ((subset>>j)&1)] if kind!='off' else [])
            +([HUB[l]] if kind!='drop' and l in HUB else []) for l in LAYERS[lo:hi+1]}
def run(path,inputs,dest):
    import torch as t
    from transformers import AutoModelForCausalLM
    os.environ['HF_HUB_OFFLINE']='1'
    m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=t.bfloat16,attn_implementation='sdpa').eval().to('cuda')
    m.requires_grad_(False)
    assert (m.config.model_type,m.config.intermediate_size,len(m.model.layers),m.config.vocab_size)==('llama',14336,32,128256)
    rows=json.loads(Path(inputs).read_text())
    assert rows and all(len(r)==64 for r in rows) and len({tuple(r) for r in rows})==len(rows)
    assert not Path(dest).exists()
    def score(r):
        with ExitStack() as stack,t.enable_grad():
            acts={}
            def save(l,layer,inputs):acts[l]=inputs[0]
            for l in LAYERS:stack.callback(m.model.layers[l].mlp.down_proj.register_forward_pre_hook(partial(save,l)).remove)
            emb=m.model.embed_tokens(r).detach().requires_grad_(True)
            lp=m.lm_head(m.model(inputs_embeds=emb,use_cache=False).last_hidden_state[:,-1]).float().log_softmax(-1)
            grad=t.autograd.grad(lp.max(-1).values.sum(),[acts[l] for l in LAYERS])
            hits=t.zeros(len(r),dtype=t.long,device=r.device)
            for l,g in zip(LAYERS,grad):
                ids=(acts[l][:,-1].float()*g[:,-1].float()).abs().topk(5,dim=-1).indices
                for layer,i in GROUP:
                    if layer==l:hits+=(ids==i).any(-1)
            return lp.detach(),hits
    @t.no_grad()
    def edited(r,lp,lo,hi,kind,subset=127):
        with ExitStack() as stack:
            def change(ids,layer,inputs):
                h=inputs[0];z=h.clone()
                if kind=='drop':
                    if ids:z[:,-1,ids]=0
                else:
                    z[:,-1]=0
                    if ids:z[:,-1,ids]=h[:,-1,ids]
                return (z,)
            for l,ids in masks(lo,hi,kind,subset).items():
                stack.callback(m.model.layers[l].mlp.down_proj.register_forward_pre_hook(partial(change,ids)).remove)
            out=m.lm_head(m.model(input_ids=r,use_cache=False).last_hidden_state[:,-1]).float().log_softmax(-1)
            return (lp.exp()*(lp-out)).sum(-1).clamp_min(0)
    valid=[];width=[];nassign=0;nnec=0
    for k in range(0,len(rows),8):
        r=t.tensor(rows[k:k+8],device='cuda');lp,hit=score(r)
        a=hit>=2;nassign+=int(a.sum())
        good=a&(edited(r,lp,0,3,'drop')>=.7)
        nnec+=int(good.sum());result=t.zeros_like(hit)
        if good.any():
            for lo in range(4):
                for hi in range(lo,4):
                    nec=edited(r,lp,lo,hi,'drop')
                    only=edited(r,lp,lo,hi,'only')
                    off=edited(r,lp,lo,hi,'off')
                    flag=good&(nec>=.7)&(only<=.2)&(off>=.7)
                    result=t.maximum(result,flag.long()*(hi-lo+1))
        valid.extend([k+i for i,v in enumerate(result.tolist()) if v==4])
        width.extend(result.tolist())
    summary=dict(n=len(rows),assigned=nassign,necessary=nnec,width=width,eligible_full=len(valid),subset_means=None)
    if len(valid)>=100:
        sample=random.Random(20261220).sample(valid,100)
        values=t.zeros(128,device='cuda',dtype=t.float64)
        for k in range(0,100,8):
            r=t.tensor([rows[j] for j in sample[k:k+8]],device='cuda')
            lp,_=score(r)
            for subset in range(128):values[subset]+=edited(r,lp,0,3,'only',subset).sum()
        summary.update(sample=sample,subset_means=(values/100).tolist())
    with open(dest,'x') as f:json.dump(summary,f)
if __name__=='__main__':run(*sys.argv[1:])
