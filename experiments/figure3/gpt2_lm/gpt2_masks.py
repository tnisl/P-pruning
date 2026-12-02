"""GPT-2 port, NOT the unpublished Figure-3 baseline implementation.

Search/rearrangement are imported from Kwon's vendored implementation.
Local changes: GPT-2 Conv1D activation gates, causal-LM Fisher gradients,
and projection-output least squares solved with a matrix-free SciPy LSMR.
"""
from contextlib import contextmanager
from types import SimpleNamespace
import sys
import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, lsmr


@contextmanager
def gates(model, heads, neurons):
    handles = []
    for i, block in enumerate(model.transformer.h):
        for projection, scale in [(block.attn.c_proj, heads[i].repeat_interleave(model.config.n_embd // model.config.n_head)),
                                  (block.mlp.c_proj, neurons[i])]:
            def hook(module, inputs, scale=scale):
                return (inputs[0] * scale.to(inputs[0].device),) + inputs[1:]
            handles.append(projection.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def fisher(model, batches):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    device = next(model.parameters()).device
    h = torch.ones(model.config.n_layer, model.config.n_head, device=device, requires_grad=True)
    n = torch.ones(model.config.n_layer, model.config.n_embd * 4, device=device, requires_grad=True)
    hg, ng = [], []
    with gates(model, h, n):
        for batch in batches:
            loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            a, b = torch.autograd.grad(loss, (h, n))
            hg.append(a.detach()); ng.append(b.detach())
    return torch.stack(hg), torch.stack(ng)


def search(model, hg, ng, ratio, source, *, rearrange=True):
    compat = source / 'third_party/mask_tuning/compat'
    sys.path.insert(0, str(compat))
    from prune.search import search_mac
    from prune.rearrange import rearrange_mask
    from efficiency.mac import compute_mask_mac
    c = SimpleNamespace(num_hidden_layers=model.config.n_layer,
                        num_attention_heads=model.config.n_head,
                        intermediate_size=model.config.n_embd * 4, hidden_size=model.config.n_embd)
    h, n = search_mac(c, hg, ng, 512, ratio)
    if rearrange:
        h, n = rearrange_mask(h, hg), rearrange_mask(n, ng)
    actual, original = compute_mask_mac(h, n, 512, c.hidden_size)
    if float(actual / original) > ratio + 1e-6:
        raise RuntimeError('Search exceeded FLOPs budget')
    return h, n, float(actual / original)


def fit_projection(x, target, weight, mask, group_size=1):
    """Fit retained group scales to a teacher projection, excluding its bias.

    Solve A*s = target without materializing token*output*group tensor.
    No post-hoc clipping of scales or changes to the pruning support.
    """
    x, weight, target = [v.detach().cpu().double().numpy() for v in (x, weight, target)]
    kept = np.flatnonzero(mask.detach().cpu().numpy())
    if not len(kept):
        return torch.zeros_like(mask), {'variables': 0}
    indices = (kept[:, None] * group_size + np.arange(group_size)).reshape(-1)
    x, weight = x[:, indices], weight[indices]
    def mv(s):
        return ((x * np.repeat(s, group_size)) @ weight).ravel()
    def rmv(y):
        z = (y.reshape(target.shape) @ weight.T) * x
        return z.reshape(len(x), len(kept), group_size).sum((0, 2))
    operator = LinearOperator((target.size, len(kept)), matvec=mv, rmatvec=rmv, dtype=np.float64)
    # Shift around the binary mask, as in upstream mask reconstruction.
    delta = lsmr(operator, target.ravel() - mv(np.ones(len(kept))),
                 damp=1.0, atol=1e-6, btol=1e-6, maxiter=200)
    scales = torch.zeros_like(mask)
    scales[torch.as_tensor(kept, device=mask.device)] = torch.as_tensor(1 + delta[0], device=mask.device, dtype=mask.dtype)
    if not torch.isfinite(scales).all():
        raise RuntimeError('Nonfinite reconstruction')
    return scales, {'stop_code': int(delta[1]), 'iterations': int(delta[2]), 'variables': len(kept)}


@torch.no_grad()
def rescale(model, batches, teacher_h, teacher_n, h, n, max_tokens=2048, neurons_only=False):
    """Sequential projection reconstruction; local GPT-2 adaptation.

    Attention is fitted before MLP in each block. Teacher uses first-stage
    searched masks, student uses previously reconstructed masks upstream.
    """
    device = next(model.parameters()).device
    audit = []
    for layer, block in enumerate(model.transformer.h):
        for kind, projection in [('head', block.attn.c_proj), ('neuron', block.mlp.c_proj)]:
            if kind == 'head' and (neurons_only or layer == 0):
                continue
            residual_module = block.ln_1 if kind == 'head' else block.ln_2
            def capture(hm, nm):
                values, residuals = [], []
                current = {}
                def residual_hook(module, inputs):
                    current['residual'] = inputs[0].detach()
                def hook(module, inputs):
                    remaining = max_tokens - sum(len(v) for v in values)
                    if remaining > 0:
                        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                        r = current['residual'].reshape(-1, current['residual'].shape[-1])
                        # Cover 32 distinct calibration blocks, not one prefix.
                        count = min(64, remaining, len(x))
                        indices = torch.linspace(0, len(x)-1, count, device=x.device).long()
                        values.append(x[indices].cpu())
                        residuals.append(r[indices].cpu())
                rh = residual_module.register_forward_pre_hook(residual_hook)
                handle = projection.register_forward_pre_hook(hook)
                try:
                    with gates(model, hm, nm):
                        for batch in batches:
                            model(**{k: v.to(device) for k, v in batch.items() if k != 'labels'})
                            if sum(len(v) for v in values) >= max_tokens:
                                break
                finally:
                    handle.remove(); rh.remove()
                return torch.cat(values), torch.cat(residuals)
            teacher_x, teacher_r = capture(teacher_h, teacher_n)
            student_x, student_r = capture(h, n)
            teacher_scale = teacher_h[layer].repeat_interleave(model.config.n_embd // model.config.n_head) if kind == 'head' else teacher_n[layer]
            weight = projection.weight.detach().cpu()
            target = (teacher_x * teacher_scale.cpu()) @ weight + teacher_r - student_r
            mask = h[layer] if kind == 'head' else n[layer]
            scales, info = fit_projection(student_x, target, weight, mask,
                model.config.n_embd // model.config.n_head if kind == 'head' else 1)
            info['tokens'] = len(student_x)
            # Upstream rejects unstable reconstruction instead of applying large scales.
            if scales.abs().max() > 10:
                audit.append({'layer':layer,'kind':kind,'rejected':'scale exceeds upstream bound',**info})
                return h,n,audit
            if kind == 'head': h[layer] = scales
            else: n[layer] = scales
            audit.append({'layer': layer, 'kind': kind, **info})
    return h, n, audit
