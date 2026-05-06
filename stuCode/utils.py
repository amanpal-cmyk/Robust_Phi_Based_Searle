
import torch
import torch.nn as nn
from model import Phi_Student
import math
def prepare_weights(model, dsrc, transfer_map):

    # destination dictionary
    ddest = model.state_dict()


    # Process destination weights
    to_keys = list(transfer_map.keys())
    for k in ddest.keys():
        found_match = False
          
        for idx, key in enumerate(to_keys):
            if k.startswith(key): 
               found_match = True
               break
        
        if found_match:
           k_dest_prefix = to_keys[idx]
           k_src_prefix = transfer_map[k_dest_prefix]
                                   
           # preserve suffix (.weight / .bias)
           suffix = k[len(k_dest_prefix):]

           # Ex: layers.0.weight --> layers.3.weight
           k_src = k_src_prefix + suffix

           if k_src not in dsrc: raise KeyError(f"prepare_weights(): " f"{k_src} not found in source dictionary")

           if ddest[k].shape == dsrc[k_src].shape:
               ddest[k] = dsrc[k_src].clone()
           else:
               raise ValueError(f"prepare_weights(): " f"shape mismatch {k} <- {k_src}, "f"{list(ddest[k].shape)} != "f"{list(dsrc[k_src].shape)}")
        else: 
           if "weight" in k and ddest[k].dim() >= 2:
             #nn.init.kaiming_normal_(ddest[k])
             nn.init.kaiming_uniform_(ddest[k])
           elif "bias" in k:
             nn.init.zeros_(ddest[k])

    # Load weights into model
    model.load_state_dict(ddest)

    return model


def get_sigma(batch_size: int, device, conf, epoch) -> torch.Tensor:
    """
    Per-image sigma sampled from Uniform(SIGMA_MIN, SIGMA_MAX).
    CLEAN_PROB fraction of the batch gets sigma=0 (clean anchor).
    Returns shape (B,).
    """
    SIGMA_MIN = conf['SIGMA_MIN']
    SIGMA_MAX = conf['SIGMA_MAX']
    if epoch/conf['EPOCHS'] < 0.3:
       SIGMA_MAX = SIGMA_MAX / 3             
    elif epoch/conf['EPOCHS'] < 0.7:
       SIGMA_MAX = (SIGMA_MAX*2) / 3 
    CLEAN_PROB = conf['CLEAN_PROB']
    sigmas = torch.FloatTensor(batch_size).uniform_(SIGMA_MIN, SIGMA_MAX).to(device)
    clean_mask = torch.rand(batch_size, device=device) < CLEAN_PROB
    sigmas[clean_mask] = 0.0
    return sigmas


def add_image_noise(images: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """
    images : (B, C, H, W) — CLIP-preprocessed, values roughly in [-2, 2]
    sigmas : (B,)
    Returns noisy images clamped to [-2.5, 2.5].
    """
    noise = torch.randn_like(images) * sigmas.view(-1, 1, 1, 1)
    return (images + noise)  #.clamp(-2.5, 2.5)
    
    

def save_checkpoint(path: str, epoch: int, model: Phi_Student,
                    optimizer: torch.optim.Optimizer, val_loss: float):
    torch.save({
        "epoch":     epoch,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "val_loss":  val_loss,
    }, path)