"""Exhaust all good supports on three binary blocks, up to independent code flips."""
from itertools import product,combinations
from collections import Counter
import json
from pathlib import Path
cube=list(product(range(2),repeat=3))
def score(vertices):
 n=len(vertices)
 choices=list(product(range(2),repeat=n-1))
 codes=[(0,)+c for c in choices]
 def graph(i,j):
  # A pair of code words must uniquely identify the two addressed coordinates.
  forbidden=[(a,b)for a,b in combinations(range(n),2) if (vertices[a][i],vertices[a][j])!=(vertices[b][i],vertices[b][j])]
  return [{u for u,y in enumerate(codes)if all(x[b]!=x[a]or y[b]!=y[a]for a,b in forbidden)}for x in codes]
 ab,ac,bc=[graph(i,j)for i,j in [(0,1),(0,2),(1,2)]]
 nsol=0;bad=0;amb=0
 for a,js in enumerate(ab):
  for b in js:
   for c in ac[a]&bc[b]:
    nsol+=1;miss=[]
    for i,label in enumerate([a,b,c]):
     e=codes[label]
     dif=sum(v[i]!=u for v,u in zip(vertices,e))
     loss=min(dif,n-dif)
     miss.append(loss);bad=max(bad,loss)
     assert loss<=8-n
    amb+=int(any(miss))
 return nsol,bad,amb
def control():
 # Exact integer targets. Opposite reader works on two commands only.
 def add(x,y):return tuple(a+b for a,b in zip(x,y))
 def neg(x):return tuple(-a for a in x)
 def proj(x,i):return tuple(a if i==j else 0 for j,a in enumerate(x))
 def f(x,i):return add(x,proj(x,i))
 def opposite(x):return add(x,add(proj(x,0),proj(x,1)))
 for x in cube:
  for i in (0,1):assert add(opposite(x),neg(proj(x,1-i)))==f(x,i)
 assert len({add(f(x,2),neg(opposite(x))) for x in cube})==8
 # With three symbols per branch a point anomaly in H is exactly removable.
 def skip(x):return (1,1,1) if x==(0,0,0) else x
 def code(x,i):return 2 if x==(0,0,0) else x[i]
 for i in range(3):
  tab=[(0,0,0),proj((1,1,1),i),(-1,-1,-1)]
  for x in cube:assert add(skip(x),tab[code(x,i)])==f(x,i)
  assert len({code(x,i)for x in cube})==3
 assert len({add(skip(x),neg(x))for x in cube})==2
def main():
 control()
 rows={}
 for n in range(1,9):
  vals=[score(v)for v in combinations(cube,n)]
  rows[n]=dict(sets=len(vals),compatible=sum(z[0]for z in vals),worst_good_misses=max(z[1]for z in vals),
               nonlocal_codes=sum(z[2]for z in vals))
 assert rows[8]['compatible']==1
 assert sum(v['sets']for v in rows.values())==255
 Path(__file__).with_name('cube.json').write_bytes((json.dumps(rows,indent=2)+'\n').encode())
 print(rows)
if __name__=='__main__':main()
