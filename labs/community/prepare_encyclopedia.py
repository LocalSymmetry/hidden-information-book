"""Optional data preparation from local WikiText rows. Reads JSONL with a 'text' field."""
import sys,json,hashlib
from pathlib import Path

def articles(rows,validation):
    out=[];title=None;lines=[]
    def emit():
        if title is None:return
        body="\n".join(lines).strip()
        if len(body)>=4800:out.append(dict(title=title,text=body,chars=len(body)))
    for i,text in enumerate(rows):
        if validation and i%100==0 and (i>=3800 or len(out)>=48):break
        if not validation and i>=4600:break
        st=text.strip()
        if st.startswith('= ') and st.endswith(' =') and not st.startswith('= ='):
            emit()
            title=st.strip("= ").strip()
            lines=[text]
        elif title is not None:lines.append(text)
    if not validation or len(out)<48:emit()
    return out
if __name__=='__main__':
    _,mode,source,target=sys.argv
    assert mode in ('validation','test')
    rows=(json.loads(line)['text'] for line in Path(source).read_text(encoding='utf8').strip().split('\n'))
    docs=articles(rows,mode=='validation')
    h=hashlib.sha256(json.dumps(docs,sort_keys=True).encode()).hexdigest()
    print(mode,'articles',len(docs),h)
    want={'test':'409211285c8b8f75c6aa081a5aa11fb030f7bada00f30199c521da2b8fe556db',
          'validation':'d159d33ca98bede338b945190c0bd49652b867a0f2bd701d5ddbac76954c47ce'}
    if want[mode]!=h:raise ValueError('Article content or order differs from the study')
    with Path(target).open("x",encoding="utf8") as f:json.dump({"articles":docs},f)
