# Optional sub-step for fresh runs that have cache_test.pt
from pathlib import Path
import torch
import numpy as np
d=torch.load(Path(__file__).with_name('cache_test.pt'),map_location="cpu",weights_only=True)
h=torch.nn.functional.normalize(d['mem'].float(),dim=-1)
w=torch.from_numpy(np.load('queries.npz')['routed'])
a=torch.softmax(w@h.transpose(-1,-2),-1)
np.savez_compressed('weights.npz',att=a.detach().numpy(),values=d['val'].numpy())
