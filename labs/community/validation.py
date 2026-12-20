"""Third-party text remains local. All group memberships are read from the frozen discovery output."""
from pathlib import Path
import torch as t,numpy as np,os,json,hashlib,random
from evaluate import arr,test_groups,save_tensor_dict
from experiment import Tail
from natural_text import chunks,attr
from collections import defaultdict

def corpus(var,fallback):
    path=Path(os.environ.get(var) or Path(fallback).read_text().strip())
    raw=path.read_bytes()
    return json.loads(raw.decode('utf8'))['articles'],hashlib.sha256(raw).hexdigest()

def validate(model,tk,say):
    w,sha=corpus('WIKI_JSON','wiki.source')
    v,vsha=corpus('WIKI_VALIDATION','confirm.source')
    prev=json.loads(Path('wiki_split.json').read_text())
    assert sha==prev['archive']
    assert len(v)==50
    # Hash all 12-token sequences, checking both old splits and the new sample.
    seen=set()
    def fingerprint(row):
        return {tuple(row[j:j+12]) for j in range(53)}
    enc=lambda a:tk.encode(a['text'],add_special_tokens=False)
    old={i:enc(w[i]) for i in prev['doc_ids']}
    for pairs in prev['offsets']:
        for i,j in pairs:
            r=old[i][j:j+64]
            assert len(r)==64
            part=fingerprint(r)
            assert part.isdisjoint(seen)
            seen.update(part)
    title=lambda a:' '.join(a['title'].strip(' =\n').lower().split())
    titles={title(a) for a in w}
    candidates=[]
    for i,a in enumerate(v):
        if title(a) in titles:continue
        titles.add(title(a))
        seq=enc(a)
        for j in range(0,len(seq)-63,64):candidates.append((i,j,seq[j:j+64]))
    random.Random(191220).shuffle(candidates)
    data=[]
    for i,j,r in candidates:
        grams=fingerprint(r)
        if grams&seen:continue
        seen.update(grams);data.append((i,j,r))
        if len(data)>=1536:break
    data=data[:len(data)//32*32]
    assert data
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    bf='wiki_banks.json'
    meta=json.loads(Path(bf).read_text())
    if Path('confirm.inputs').exists():
        assert digest(bf).upper()+' wiki_banks.json' in Path('confirm.inputs').read_text()
    Path('valid_split.json').write_text(json.dumps(dict(bank=digest(bf),archive=vsha,
          offsets=[(i,j) for i,j,_ in data],articles=len(set(i for i,_,_ in data)))))
    say('fresh validation',len(data),'contexts',len(set(i for i,_,_ in data)),'articles')
    out=defaultdict(list);spans=[];count=0
    for j,doc,x in chunks(data):
        m=Tail(model,x)
        try:
            attr(m)
            out['doc'].append(np.asarray(doc))
            out['top'].append(arr(m.top).astype(np.int16))
            out['clean_peak'].append(arr(m.clean.max(-1).values.exp()))
            with t.no_grad():
                values,rows,nt=test_groups(m,meta['hubs'],meta['groups'])
                count+=nt
                for i,stats in values.items():
                    for name,f in zip(('assigned','drop','width','full'),stats):out['ns_'+i+'_'+name].append(f)
                for record in rows:record[1]+=j
                spans.extend(rows)
        finally: m.close()
        del m
        if j%128==0:say('validation batch',j,'spans',len(spans),'interventions',count)
    np.save('valid_spans.npy',np.asarray(spans,dtype=np.float64).reshape(-1,8))
    save_tensor_dict(Path('valid.npz'),out)
    say('verification run complete',count)
