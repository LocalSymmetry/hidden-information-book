"""Replay exact certified copying spans. See REPLAY.md. No fitting."""
from collections import defaultdict
from pathlib import Path
import json, numpy as np, torch as t
from experiment import batches,Tail,tvlog,D,LO
from evaluate import kl
@t.no_grad()
def replay(model,say):
    worlds=json.loads(Path('worlds.json').read_text())
    bank=json.loads(Path('banks.json').read_text())
    assert not bank['hubs']
    groups=bank['groups']
    records=[]
    for suite in ('entry','slots'):
        eligible=set(bank['banks']['short_cpm'])|{'pooled'}
        passing=defaultdict(list)
        for k,r,a,b,global_drop,local,only,off in np.load(suite+'_spans.npy'):
            name=list(groups)[int(k)]
            if name not in eligible or not (global_drop>=.7 and local>=.7 and only<=.2 and off>=.7):continue
            ls=sorted({i//D for i in groups[name]})[int(a):int(b)+1]
            ids=sorted(i for i in groups[name] if i//D in ls)
            passing[int(r)//32].append((int(r),name,int(a),int(b),ids,[local,only,off]))
        for batch,(_,x) in enumerate(batches(worlds,suite)):
            if batch not in passing:continue
            m=Tail(model,x)
            try:
                m.measure()
                for row,name,lo,hi,ids,expected in passing[batch]:
                    j=row%32
                    refs=[int(m.win[j^q]) for q in range(4)]
                    assert len(set(refs))==4
                    mask=t.zeros((14,D),device=x.device,dtype=t.bool)
                    mask.view(-1)[ids]=True
                    layers=sorted({i//D for i in ids})
                    def run(mode,q=0):
                        def edit(l,h):
                            if l not in layers:return h
                            keep=mask[l][None,None,:]
                            if mode=='drop':return h.masked_fill(keep,0)
                            if mode=='only':return h.masked_fill(~keep,0)
                            if mode=='off':return t.zeros_like(h)
                            other=h if mode=='live' else t.zeros_like(h)
                            return t.where(keep,m.act[m.ix^q,l:l+1,:],other)
                        lp=m.step(edit).log_softmax(-1)[j]
                        winner=int(lp.argmax())
                        return dict(role="OKTD"[refs.index(winner)] if winner in refs else "X",
                             kl=float(kl(m.clean[j],lp)),tv=[float(tvlog(m.clean[j^i],lp)) for i in range(4)])
                    base=[run(mode)['kl'] for mode in ('drop','only','off')]
                    assert base[0]>=.7 and base[1]<=.2 and base[2]>=.7,(row,name,base,expected)
                    modes={mode:{label:run(mode,q) for label,q in [('self',0),('key',1),('table',2),('both',3),('sham',5)]}
                           for mode in ('live','clamp')}
                    assert modes['live']['self']['tv'][0]<1e-5
                    records.append(dict(suite=suite,row=row,group=name,start=lo,last=hi,ids=ids,
                                   layers=[l+LO for l in layers],expected=expected,repeat=base,**modes))
                    say(suite,row,name,lo,hi,modes['live']['both']['role'],modes['clamp']['self']['kl'])
            finally:m.close()
    Path("replay.json").write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    say("replayed",len(records))
