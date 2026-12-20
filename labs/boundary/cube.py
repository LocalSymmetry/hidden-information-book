"""Reproduce the native two-box grid. No downloads. QWEN_DIR must point to local Qwen3-4B."""
from pathlib import Path
import os, sys, itertools, json, time
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
import torch as t
import transformers as tf
from transformers import AutoTokenizer,Qwen3ForCausalLM
t.set_num_threads(4)
t.manual_seed(9133)
t.set_grad_enabled(False)
path=os.environ['QWEN_DIR']
info={'torch':str(t.__version__),'transformers':tf.__version__,'gpu':t.cuda.get_device_name(),
      'snapshot':Path(path).name,'python':sys.version.split()[0],'precision':'BF16, FP32 selected output head','attention':'sdpa'}
def say(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
say(info)
tk=AutoTokenizer.from_pretrained(path,local_files_only=True)
L='ABCD'
choices=[list(L),list(L),['Yes','No']]
qs=['What is in box '+s+'? Reply with just its capital letter.' for s in '12']+['Do the two boxes contain the same letter? Reply with just Yes or No.']
def enc(s):return tk.encode(s,add_special_tokens=False)
def prompt(a,b,order):
    ss=['Box 1: '+a,'Box 2: '+b]
    return ss[order]+'\n'+ss[1-order]
def chat(p):return tk.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def T(x):return t.tensor(x,device='cuda',dtype=t.long)
def one(s):
    v=enc(s)
    assert len(v)==1,(s,v)
    return v[0]
cid=[[one(x) for x in lab] for lab in choices]
def spec(order):
    x=[];tails={}
    for a,b in itertools.product(L,repeat=2):
        s=prompt(a,b,order)
        prefix=None
        for j,q in enumerate(qs):
            seq=chat(s+'\n'+q)
            a1=seq[:seq.index(s)+len(s)]
            if prefix is None:prefix=enc(a1)
            assert enc(a1)==prefix and enc(seq)[:len(prefix)]==prefix
            for z,k in zip(choices[j],cid[j]):assert enc(seq+z)==enc(seq)+[k]
            rest=enc(seq)[len(prefix):]
            assert tails.setdefault(j,rest)==rest
        x.append(prefix)
    assert len(set(map(len,x)))==1
    pos=[[i for i,(a,b) in enumerate(zip(x[0],x[k])) if a!=b] for k in [4,1]]
    assert list(map(len,pos))==[1,1]
    pos=[v[0] for v in pos]
    assert pos[1-order]==len(x[0])-1
    return x,pos,tails
specs=[spec(o) for o in (0,1)]
say('tokens',[(len(x[0]),pos) for x,pos,_ in specs],cid)
kw={'device_map':{'':'cuda:0'}} if tf.utils.is_accelerate_available() else {}
model=Qwen3ForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=t.bfloat16,attn_implementation='sdpa',**kw).eval().to('cuda')
net=model.model
W=[model.lm_head.weight[T(y)].float() for y in cid]
info.update(questions=qs,format=[prompt('A','B',o) for o in (0,1)],answers=choices,assistant=chat('PROMPT'),batch=16)
out={'info':info,'orders':[]}

def grid(o,shift,masks,other=0,chunk=3):
    x,pos,tails=specs[o];start=min(pos);n=len(x[0])-start
    assert n==7
    step=[4,1][o]
    target=[i+step*((i//step%4+shift)%4-i//step%4) for i in range(16)]
    k=4//step
    src=[i+k*((i//k%4+other)%4-i//k%4) for i in target]
    base=net(input_ids=T(x),use_cache=True).past_key_values
    rows={}
    for s in range(0,len(masks),chunk):
        ms=masks[s:s+chunk]
        take=T([[src[i] if j>=start and m>>(j-start)&1 else i for j in range(len(x[0]))] for m in ms for i in range(16)])
        ix=T(list(range(len(x[0]))))[None]
        for m in ms:rows[str(m)]=[]
        for j in range(3):
            cache=tf.DynamicCache()
            for layer in range(len(net.layers)):
                a,b=base[layer]
                def get(v):return v.transpose(1,2)[take,ix].transpose(1,2).contiguous()
                cache.update(get(a),get(b),layer)
            h=net(input_ids=T([tails[j]]*(16*len(ms))),past_key_values=cache,use_cache=True).last_hidden_state[:,-1]
            answers=(h.float()@W[j].T).cpu().reshape(len(ms),16,-1).tolist()
            for m,sub in zip(ms,answers):rows[str(m)].append(sub)
            del cache
        if s%15==0:say('batch',s,len(masks),o,shift,other)
    return dict(order=o,shift=shift,other=other,src=src,target=target,scores=rows)
def save(path,obj):Path(path).write_text(json.dumps(obj,separators=(',',':'))+'\n',encoding='utf8')
info['sites']=[tk.decode([v]) for v in specs[0][0][0][-7:]]
info['batch']='16 per mask, up to 3 masks per batch'
if '--confirm' not in sys.argv:
    save('cube.json',dict(info=info,grid=grid(0,1,list(range(128)))))
    say('discovery done')
else:
    chosen=json.loads(Path('selected.json').read_text())
    rows=[]
    for o,shift,other in itertools.product((0,1),(1,2,3),range(4)):
        if (o,shift,other)==(0,1,0):continue
        rows.append(grid(o,shift,chosen if other else sorted(set(chosen+[0,127])) ,other))
    save('confirm.json',dict(info=info,grid=rows))
    say('confirm done')
    save('obstruction.json',dict(info=info,grid=grid(0,1,list(range(128)),1)))
    say('obstruction done')
