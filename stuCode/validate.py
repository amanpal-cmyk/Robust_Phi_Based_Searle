
import torch
from torch.utils.data import DataLoader
from model import Phi, FeatureHooks
from loss import cosine_dist
 
@torch.no_grad()
def evaluate(loader: DataLoader, student: Phi, hooks: FeatureHooks, clip_model, conf) -> dict:
    student.eval()
    totals = {"L1": 0.0, "L2": 0.0, "L3": 0.0, "total": 0.0}
    n = 0
    DEVICE = conf['DEVICE']
    LAMBDA_L1 = conf['LAMBDA_L1']
    LAMBDA_L2 = conf['LAMBDA_L2']
    LAMBDA_OUT = conf['LAMBDA_OUT']
    
    for images, t_l1, t_l2, t_out in loader:
        images = images.to(DEVICE)
        t_l1, t_l2, t_out = t_l1.to(DEVICE), t_l2.to(DEVICE), t_out.to(DEVICE)

        feats = clip_model.encode_image(images).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)

        s_out = student(feats)
        L1    = cosine_dist(t_l1, hooks.layer1)
        L2    = cosine_dist(t_l2, hooks.layer2)
        L3    = cosine_dist(t_out, s_out)
        loss  = LAMBDA_L1 * L1 + LAMBDA_L2 * L2 + LAMBDA_OUT * L3

        bs = images.size(0)
        totals["L1"]    += L1.item()    * bs
        totals["L2"]    += L2.item()    * bs
        totals["L3"]    += L3.item()    * bs
        totals["total"] += loss.item()  * bs
        n += bs

    return {k: v / n for k, v in totals.items()}