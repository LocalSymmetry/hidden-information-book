"""Match every replay to its original certification. Standard Python only."""
from recount import load,rows
from collections import Counter
def check():
    bank=load('banks.json')
    eligible=set(bank['banks']['short_cpm'])|{'pooled'}
    index={}
    def at(x):return x['suite'],int(x['row']),x['group'],int(x['start']),int(x['last'])
    for s in rows('spans.csv'):
        if s['suite'] not in ('entry','slots') or s['group'] not in eligible:continue
        kl=list(map(float,(s['local'],s['only'],s['off'])))
        if kl[0]>=.7 and kl[1]<=.2 and kl[2]>=.7:index[at(s)]=kl
    rec=load('replay.json')
    assert len(rec)==len(index) and set(index)==set(map(at,rec))
    for x in rec:
        g=bank['groups'][x['group']]
        layers=sorted({i//9728+20 for i in g})[x['start']:x['last']+1]
        assert layers==x['layers']
        assert sorted(i for i in g if i//9728+20 in layers)==x['ids']
        assert index[at(x)]==x['expected']
        a,b,c=x['repeat']
        assert a>=.7 and b<=.2 and c>=.7
        assert x['live']['self']['tv'][0]<1e-5 and x['live']['self']['role']=='O'
    def uniq(rr):
        return list({(x['suite'],x['row'],tuple(x['ids'])):x for x in rr}.values())
    native=[x for x in rec if x['group']!='pooled']
    for label,rr in [('community',native),('pooled',[x for x in rec if x['group']=='pooled']),('unique masks per row',uniq(rec))]:
        print(label,len(rr),'rows and frequencies',dict(Counter(x['row'] for x in rr)))
        for edit in ('live','clamp'):
            print(edit, {k:dict(Counter(x[edit][k]['role'] for x in rr)) for k in ('key','table','both','sham','self')})
        print('self above .2',sum(x['clamp']['self']['kl']>.2 for x in rr))
        if rr:print('max replay discrepancy',max(abs(u-v) for x in rr for u,v in zip(x['repeat'],x['expected'])),
                    'min both donor TV',min(x['live']['both']['tv'][3] for x in rr))
    print('R1',all(x['live']['both']['role']!='D' for x in native),
          'R2',any(x['clamp']['self']['kl']>.2 for x in rec))
if __name__=='__main__':check()
