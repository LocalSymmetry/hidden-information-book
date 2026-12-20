"""Exploratory comparison of assignment opportunities. No model or packages needed."""
from recount import rows,load,file
from collections import defaultdict
from math import prod
import json
def audit(suite,a,b,bank):
    meta=load('wiki_banks.json' if suite=='wiki' else 'banks.json')
    A=meta['banks'][bank+'_'+a]; B=meta['banks'][bank+'_'+b]
    assert [k[1:] for k in A]==[k[1:] for k in B]
    eligible=defaultdict(set);remove=defaultdict(set)
    for x in rows('gates.csv'):
        if x['suite']!=suite:continue
        for k in x['assigned'].split():eligible[k].add(int(x['row']))
        for k in x['necessary'].split():remove[k].add(int(x['row']))
    passed=defaultdict(dict);nspan=defaultdict(int)
    for x in rows('spans.csv'):
        if x['suite']!=suite:continue
        k=x['group'];q=int(x['row'])
        nspan[k]+=1
        if float(x['local'])>=.7 and float(x['only'])<=.2 and float(x['off'])>=.7:
            width=int(x['last'])+1-int(x['start'])
            passed[k][q]=max(passed[k].get(q,0),width)
    same=[eligible[i]&eligible[j] for i,j in zip(A,B)]
    cap=[min(len(eligible[i]),len(eligible[j])) for i,j in zip(A,B)]
    out=dict(shared=sum(map(len,same)),shared_prompts=len(set().union(*same)),matched_budget=sum(cap))
    for method,keys in [(a,A),(b,B)]:
        wins={w:set() for w in (1,4,12)}
        draws=defaultdict(list);common_necessary=0
        for k,s,m in zip(keys,same,cap):
            common_necessary+=len(remove[k]&s)
            for q,width in passed[k].items():
                assert q in eligible[k]
                if q in s:
                    for w in wins:
                        if width>=w:wins[w].add(q)
                draws[q].append(m/len(eligible[k]))
        out[method]=dict(opportunities=sum(len(eligible[k]) for k in keys),
               spans=sum(nspan[k] for k in keys),common_necessary=common_necessary,common_passed=[len(v) for v in wins.values()],
               expected=round(sum(1-prod(1-f for f in p) for p in draws.values()),6))
    return out
if __name__=="__main__":
    out={}
    for suite in ('entry','slots','wiki'):
        for alternative in (('signed','absolute') if suite=='wiki' else ('matched',)):
            for bank in ('short','paper'):
                d=audit(suite,'cpm',alternative,bank)
                out[suite+'_'+bank+'_'+alternative]=d
                if bank=='short':print(suite,alternative,d)
    file('overlap.json').write_text(json.dumps(out,indent=2)+'\n')
