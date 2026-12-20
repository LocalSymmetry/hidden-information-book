"""Use in a clean copy containing only code files. Set QWEN_DIR, WIKI_JSON and WIKI_VALIDATION.
Set GRAPH_PYTHON to a different Python executable with NumPy and Numba if needed."""
import os,sys,subprocess,shutil
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
if __name__=='__main__':
    for key in ['QWEN_DIR','WIKI_JSON','WIKI_VALIDATION']:
        if not Path(os.environ[key]).exists():raise FileNotFoundError(key)
    if any(Path(p).exists() for p in ['graph.json','fit.npz','valid.npz','wiki_fit.npz','wiki_banks.json','results.json','gates.csv']):
        raise RuntimeError("Use a fresh working directory with only the Python files. Keep previous data separate.")
    def go(name,python=sys.executable):
        subprocess.run([python,'-u','-B',name+'.py'],check=True)
    def cpu_collect(name):
        return subprocess.Popen([os.environ.get('GRAPH_PYTHON',sys.executable),'-u','-B',name+'.py'])
    Path('evaluate.ready').touch(exist_ok=False)
    p=cpu_collect('graph')
    try:go('worker')
    finally:
        if p.poll() is None:p.terminate()
        p.wait()
    p=cpu_collect('wiki_graph')
    try:go('prose_worker')
    finally:
        if p.poll() is None:p.terminate()
        p.wait()
    for file in ['report','prose_report','confirm_scores','tables','recount','overlap','audit_replay','audit_onehit','separation']:
        go(file)
