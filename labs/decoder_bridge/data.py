"""Fresh randomized bijections and held-out crossed worlds. No model dependencies."""
import random
L='ABCDEFGH'
def dest(row):
    path=[row['x']]
    for m in row['maps']:path.append(m[path[-1]])
    return path
def make(split):
    r=random.Random({'train':2026122001,'dev':2026122002,'test':2026122003,'deep':2026122004,'word':2026122005}[split])
    def perm():return r.sample(range(8),8)
    def row(ms,os,x,i,world):
        z=dict(maps=ms,order=os,x=x,id=i,world=world,word=split=='word')
        z['path']=dest(z);return z
    for i in range(dict(train=256,dev=32,test=64,deep=64,word=64)[split]):
        x=r.randrange(8)
        k=4 if split=='deep' else 2
        o=[perm() for j in range(k)]
        if split in ('dev','test'):
            while True:
                a=[perm(),perm()];b=[perm(),perm()]
                if len({v[u[x]] for u in a for v in b})==4:break
            for d in range(4):yield row([a[d//2],b[d%2]],o,x,i,d)
        else:yield row([perm() for j in range(k)],o,x,i,0)
def fields(row):
    k=len(row['maps']);sep=' maps to ' if row['word'] else ' -> '
    table=['Map '+str(i+1)+':'+','.join(' '+L[j]+sep+L[p[j]] for j in order) for i,(p,order) in enumerate(zip(row['maps'],row['order']))]
    intro='Follow the maps in order. Reply with one capital letter.\n'
    start='\nStart: '+L[row['x']]+'.\n'
    direct='After '+' then '.join('map '+str(i+1) for i in range(k))+', the final letter is'
    steps=[('' if i==0 else '.\n')+'After map '+str(i+1)+' the letter is' for i in range(k)]
    return intro,table,start,direct,steps
