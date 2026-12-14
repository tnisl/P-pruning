from pathlib import Path
import torch
from transformers import GPT2Config,GPT2LMHeadModel
from gpt2_masks import gates,rescale
from importlib.util import spec_from_file_location,module_from_spec
source = Path(__file__).resolve().parents[2] / 'shared' / 'pruning_source'
spec=spec_from_file_location('kcm', source / 'src/mask/kcm.py'); k=module_from_spec(spec);spec.loader.exec_module(k)
torch.set_num_threads(2);torch.manual_seed(12)
m=GPT2LMHeadModel(GPT2Config(n_layer=2,n_head=2,n_embd=8,n_positions=32,n_ctx=32,vocab_size=31)).eval()
b=[{'input_ids':torch.randint(0,31,(1,16)), 'attention_mask':torch.ones(1,16,dtype=torch.long)} for _ in range(4)]
h=torch.ones(2,2);n=torch.ones(2,32)
x=m(**b[0]).logits.detach()
h1,n1,audit=rescale(m,b,h,n,h.clone(),n.clone(),max_tokens=64)
with gates(m,h1,n1): y=m(**b[0]).logits
assert torch.allclose(x,y,atol=1e-6), (x-y).abs().max()
assert all(v['tokens']==64 for v in audit)
mask=n.clone();mask[:,::4]=0
_,scales,audit=rescale(m,b,h,n,h.clone(),mask,max_tokens=64,neurons_only=True)
assert torch.isfinite(scales).all() and (scales[:,::4]==0).all()
recipe={'masks':[v.bool() for v in mask], 'scales':list(scales)}
import copy
pruned=k.apply_recipe(copy.deepcopy(m),recipe)
with gates(m,h,scales): expected=m(**b[0]).logits
assert torch.allclose(expected,pruned(**b[0]).logits,atol=1e-6)
assert len(audit)==2
print('PASS: identity reconstruction, token coverage, fixed pruning support, KCM physical-pruning/gating equivalence')
