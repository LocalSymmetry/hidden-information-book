import random,itertools
from pathlib import Path
import json

def make(tk):
    rng=random.Random(20261220)
    letters="ABCDEFGHIJKLMNOP"
    codes=[tk.encode(l,add_special_tokens=False) for l in letters]
    assert all(len(c)==1 for c in codes) and len(set(x[0] for x in codes))==len(letters)
    forms=[
        ("Box 1: {}\nBox 2: {}", "What is in box {}? Reply with just its capital letter."),
        ("Bin 1 contains {}.\nBin 2 contains {}.", "Which letter is in bin {}? Answer with the letter only."),
        ("Entry 1 = {}\nEntry 2 = {}", "Give only the capital letter for entry {}."),
        ("Slot 1 holds {}.\nSlot 3 holds X.\nSlot 2 holds {}.\nSlot 4 holds Z.", "Read slot {}. Answer with just its capital letter.")]
    contexts=list(itertools.combinations(letters,4))
    rng.shuffle(contexts)
    worlds=[]
    ids_for_record=random.Random(924381).sample(range(1000,10000),352)
    seen=set()
    for split,n,formats in [('fit',192,(0,1)),('choose',32,(0,1)),('entry',64,(2,)),('slots',64,(3,))]:
        for w in range(n):
            f=formats[w%len(formats)]
            title,query=forms[f]
            symbols=list(contexts.pop())
            rng.shuffle(symbols)
            tokens=[]; answers=[]
            for i in range(8):
                table=(i&2);key=i&1;rev=(i>>2)&1
                val=[symbols[table+(j^rev)] for j in (0,1)]
                txt='Record '+str(ids_for_record[len(worlds)])+'\n'+title.format(*val)+'\n'+query.format(1+key)
                chat=tk.apply_chat_template([{'role':'user','content':txt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                ids=tk.encode(chat,add_special_tokens=False)
                assert tuple(ids) not in seen
                seen.add(tuple(ids))
                tokens.append(ids)
                answers.append(codes[letters.index(val[key])][0])
            assert len(set(map(len,tokens)))==1
            assert all(len({answers[i^j] for j in range(4)})==4 and answers[i]==answers[i^5] for i in range(8))
            worlds.append(dict(split=split,family=f,index=w,letters=''.join(symbols),tokens=tokens,answers=answers))
    Path("worlds.json").write_text(json.dumps(worlds,separators=(',',':')))
    return worlds
