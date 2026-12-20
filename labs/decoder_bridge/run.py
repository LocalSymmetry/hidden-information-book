"""Run in a fresh directory. Set QWEN_DIR to the local Qwen3-4B snapshot."""
import os,json,time,sys,pathlib,platform
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import torch as t
import torch.nn.functional as F
import transformers as tf
from transformers import AutoTokenizer,Qwen3ForCausalLM
import numpy as np
def say(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
t.set_num_threads(4)
t.manual_seed(9133)
t.set_grad_enabled(False)
path=os.environ["QWEN_DIR"]
info={'torch':t.__version__,'transformers':tf.__version__,'numpy':np.__version__,'gpu':t.cuda.get_device_name(),'snapshot':Path(path).name,'python':platform.python_version()}
say('starting',info)
tk=AutoTokenizer.from_pretrained(path,local_files_only=True)
extra=dict(num_hidden_layers=8) if '--direction' in sys.argv else {}
model=Qwen3ForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=t.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'} if tf.utils.is_accelerate_available() else None,**extra).eval().to('cuda')
net=model.model
say('loaded',t.cuda.mem_get_info())
if '--direction' in sys.argv:
    from direction import run
elif '--follow' in sys.argv:
    from follow import run
else:
    from study import run
run(tk,model,info,say)
