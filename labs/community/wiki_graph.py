import os,time,json
from pathlib import Path
import numpy as np
from graph import selfcheck,build
if __name__=="__main__":
    selfcheck()
    for _ in range(1500):
        if Path('wiki_fit.npz').exists():break
        time.sleep(1)
    g=build(np.load('wiki_fit.npz',allow_pickle=False))
    # The copy-specific fixed sets are not used for prose.
    del g['fixed']
    Path('wiki_graph.tmp').write_text(json.dumps(g))
    os.replace('wiki_graph.tmp','wiki_graph.json')
