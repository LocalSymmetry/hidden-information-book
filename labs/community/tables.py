"""Export portable, text-only records. Does not copy any article text, weights or prompts."""
import numpy as np, csv, json,collections
from pathlib import Path
def write():
    copy=json.loads(Path('results.json').read_text())['template']
    methods=list(copy['entry']['methods'])
    with open('edits.csv','w',newline='') as f:
        p=csv.writer(f,lineterminator='\n')
        p.writerow(['suite','world','row','clean','distinct']+[k+'_'+s for k in methods for s in ['role','tv','sham','norm','damage']])
        for suite in ('entry','slots'):
            z=dict(np.load(suite+'.npz'))
            for i in range(len(z['winner'])):
                refs=[z['winner'][i^j] for j in range(4)]
                row=[suite,i//8,i%8,int(z['winner'][i]==z['ans'][i]),int(len(set(refs))==4)]
                for k in methods:
                    b=z[k+'_swap_top'][i]
                    row+=[('O','K','T','D')[refs.index(b)] if b in refs else 'X',
                          str(z[k+'_swap_donorTV'][i]),str(z[k+'_control_oldTV'][i]),str(z[k+'_swap_norm'][i]),
                          int(z[k+'_control_top'][i]!=refs[0])]
                p.writerow(row)
    with open('gates.csv','w',newline='') as f,open('spans.csv','w',newline='') as g:
        p=csv.writer(f,lineterminator='\n');q=csv.writer(g,lineterminator='\n')
        p.writerow(['suite','row','cluster','assigned','necessary'])
        q.writerow(['suite','row','group','start','last','drop','local','only','off'])
        for suite in ('entry','slots','wiki','valid'):
            z=dict(np.load(suite+'.npz'))
            meta=json.loads(Path('wiki_banks.json' if suite in ('wiki','valid') else 'banks.json').read_text())
            groups=list(meta['groups'])
            for i in range(len(z['doc'] if suite in ('wiki','valid') else z['tag'])):
                assigned=' '.join(k for k in groups if z['ns_'+k+'_assigned'][i])
                success=' '.join(k for k in groups if z['ns_'+k+'_drop'][i]>=.7)
                p.writerow([suite,i,int(z['doc'][i]) if suite in ('wiki','valid') else i//8,assigned,success])
            for k,r,a,b,drop,loc,only,off in np.load(suite+'_spans.npy'):
                # Exact decimal roundtrips of the float32 KL values, compared as Python floats.
                q.writerow([suite,int(r),groups[int(k)],int(a),int(b)]+[repr(float(x)) for x in (drop,loc,only,off)])
    lines=Path('spans.csv').read_text().splitlines()
    for i in range(1,len(lines),3400):
        Path(f'spans_{i//3400:02}.csv').write_bytes(('\n'.join(lines[:1]+lines[i:i+3400])+'\n').encode())
if __name__=='__main__':write()
