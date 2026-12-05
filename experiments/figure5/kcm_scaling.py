"""Reconstruct dense FFN outputs by scaling the retained KCM neurons."""
import torch

RIDGE_RELATIVE = 1e-6


@torch.no_grad()
def fit_ffn_scales(activations, weight, neuron_mask):
    """Fit one scale per retained neuron, in the order used by prune_ffn."""
    keep = torch.where(neuron_mask.cpu() == 1)[0]
    if keep.numel() in (0, weight.shape[1]):
        return torch.ones(keep.numel())

    activations = activations.detach().to(device="cpu", dtype=torch.float64)
    weight = weight.detach().to(device="cpu", dtype=torch.float64)
    retained_activations = activations.index_select(1, keep)
    retained_weight = weight.index_select(1, keep)
    # Each design column is vec(activation_i outer weight_i).
    # Form its Gram matrix without materializing the token × output × neuron design.
    gram = retained_activations.T @ retained_activations
    gram.mul_(retained_weight.T @ retained_weight)
    rhs = (retained_activations * ((activations @ weight.T) @ retained_weight)).sum(dim=0)
    ridge = (RIDGE_RELATIVE * gram.diagonal().mean()).clamp_min(torch.finfo(gram.dtype).eps)
    gram.diagonal().add_(ridge)
    scales = torch.linalg.solve(gram, rhs + ridge).float()
    if not torch.isfinite(scales).all():
        raise RuntimeError("KCM FFN reconstruction produced non-finite scales")
    return scales


@torch.no_grad()
def apply_ffn_scales(arch, factors):
    """Fold scales into the already-pruned BERT output projections."""
    if len(factors) != arch.model_config["layer_num"]:
        raise ValueError("Expected KCM scaling factors for each encoder layer")
    for layer, scales in enumerate(factors):
        weight = arch.get_ffn2(layer).weight
        if scales.shape != (weight.shape[1],) or not torch.isfinite(scales).all():
            raise ValueError(f"Invalid KCM FFN scaling factors for layer {layer}")
        weight.mul_(scales.to(weight)[None, :])
