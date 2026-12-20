"""Render the static lab from the two raw 128-mask grids. Only the Python standard library."""
from pathlib import Path
from cube_score import read
from box_score import p,top,tv
import argparse
import json
def payload(g,clean,other):
    assert g['order']==0 and g['shift']==1 and g['other']==other
    allrows=[]
    for k in range(16):
        a,b=divmod(k,4);c=(a+1)%4;d=(b+other)%4
        target=c*4+b
        assert g['src'][k]==4*c+d and g['target'][k]==target
        grid=[]
        for m in range(128):
            values=[u[k] for u in g['scores'][str(m)]]
            pred=[top(v) for v in values]
            delta=max(tv(v,clean[j][target]) for j,v in enumerate(values))
            expected=[c if m&2 else a,d if m&64 else b,int((c!=d) if m&64 else (a!=b))]
            assert pred==expected,(m,k,other,pred,expected)
            confidence = [p(v)[winner] for v, winner in zip(values, pred)]
            grid.append(pred + [float(format(x, '.8g')) for x in (delta, *confidence)])
        allrows.append(grid)
    return allrows
if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('two-boxes.html'))
    output = parser.parse_args().output
    clean=read('boxes')['orders'][0]['clean']
    grids=[payload(read(name)['grid'],clean,i) for i,name in enumerate(('cube','obstruction'))]
    html=Path('lab-base.html').read_text(encoding='utf8')
    assert html.count('__GRIDS__')==1
    h=html.replace('__GRIDS__',json.dumps(grids,separators=(',',':')))
    output.write_bytes(h.encode())
    print('All 12,288 choices on the two cubes verified',len(h.encode()))
