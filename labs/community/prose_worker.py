"""Use a local, read-only Qwen3 checkpoint. Set QWEN_DIR. No remote dependencies."""
import os,sys,time,json,platform
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
def say(*a): print(time.strftime("%H:%M:%S"),*a,flush=True)
say("loading runtime")
import torch as t, numpy as np, transformers as tf
from transformers import AutoTokenizer,Qwen3ForCausalLM
t.set_num_threads(3)
t.manual_seed(20261220)
path=Path(os.environ['QWEN_DIR'])
info=dict(model=path.name,torch=t.__version__,transformers=tf.__version__,numpy=np.__version__,python=platform.python_version(),device=t.cuda.get_device_name(),precision='bfloat16',attention='sdpa')
say(info,t.cuda.mem_get_info())
tk=AutoTokenizer.from_pretrained(path,local_files_only=True)
model=Qwen3ForCausalLM.from_pretrained(path,local_files_only=True,dtype=t.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"} if tf.utils.is_accelerate_available() else None).eval().to("cuda")
model.requires_grad_(False)
assert len(model.model.layers)==36 and model.config.intermediate_size==9728
say("loaded",t.cuda.mem_get_info())
from natural_text import natural_text
from validation import validate
from replay import replay
natural_text(model,tk,say)
validate(model,tk,say)
replay(model,say)
from onehit import run
run(model,tk,say)
