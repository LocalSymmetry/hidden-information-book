"""Apply the one-hit evaluation screen in the paper to the frozen six-resolution banks."""
from pathlib import Path
import csv,json
import torch as t,numpy as np
from experiment import Tail,batches,D
from natural_text import attr,chunks
from validation import corpus
from evaluate import test_groups,arr

def read(s):return json.loads(Path(s).read_text())

def inputs(suite,tk):
    if suite in ('entry','slots'):
        for b,(_,x) in enumerate(batches(read('worlds.json'),suite)):yield b*32,x
        return
    docs,h=corpus(*(('WIKI_JSON','wiki.source') if suite=='wiki' else ('WIKI_VALIDATION','confirm.source')))
    info=read(suite+'_split.json')
    assert h==info['archive']
    ix=info['offsets'][1] if suite=='wiki' else info['offsets']
    seq=[tk.encode(q['text'],add_special_tokens=False) for q in docs]
    records=[(i,j,seq[i][j:j+64]) for i,j in ix]
    for j,_,x in chunks(records):yield j,x

def run(model,tk,say):
    with open('onehit.tmp','w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['suite','row','group','hits','drop','intervals'])
        for suite in ('valid','wiki','entry','slots'):
            meta=read('wiki_banks.json' if suite in ('wiki','valid') else 'banks.json')
            keys=[k for name,b in meta['banks'].items() if name.startswith('paper_') for k in b]
            groups={k:meta['groups'][k] for k in keys}
            old=np.load(suite+'.npz')
            assigned={k:old['ns_'+k+'_assigned'] for k in keys}
            oldwidth={k:old['ns_'+k+'_width'] for k in keys}
            top=old['top'] if 'top' in old else None
            winners=old['winner'] if 'winner' in old else None
            total=tested=0
            for start,x in inputs(suite,tk):
                m=Tail(model,x)
                try:
                    attr(m)
                    hits=arr(m.top)
                    if top is not None:assert np.array_equal(top[start:start+32],hits)
                    else:assert np.array_equal(winners[start:start+32],arr(m.win))
                    gids=(hits+D*np.arange(14)[None,:,None]).reshape(32,-1)
                    with t.no_grad():stats,spans,count=test_groups(m,meta['hubs'],groups,min_hits=1)
                    total+=count
                    for i,k in enumerate(keys):
                        n=np.isin(gids,groups[k]).sum(1)
                        a,drop,width,full=stats[k]
                        assert np.array_equal(n>=1,a) and np.array_equal(n>=2,assigned[k][start:start+32])
                        assert np.array_equal(width*(n>=2),oldwidth[k][start:start+32])
                        for j in np.flatnonzero(a):
                            allsp=[s[2:4]+s[5:] for s in spans if s[0]==i and s[1]==j]
                            writer.writerow([suite,start+j,k,n[j],repr(float(drop[j])),json.dumps(allsp,separators=(',',':'))])
                            tested+=1
                finally:m.close()
                del m
                if start%256==0:say(suite,start,total,tested)
            f.flush()
            say('completed',suite,total,tested)
    Path('onehit.tmp').replace('onehit.csv')
