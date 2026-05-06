import torch
import torch.nn.functional as F

# ─────────────────────────────────────────────
# Loss
# ─────────────────────────────────────────────
def cosine_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(a, b, dim=-1).mean()
