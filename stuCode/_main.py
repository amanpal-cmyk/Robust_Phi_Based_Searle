import os
import random
from pathlib import Path

from datetime import datetime
import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm
import yaml
import pandas as pd

from dataset import FeatureDataset
from model import Phi, Phi_Student ,FeatureHooks
from loss import cosine_dist
from validate import evaluate
from utils import get_sigma,add_image_noise,save_checkpoint, prepare_weights
  
# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main(conf, out_dir):
    columns = ['epoch', 'trnlossAvg', 'xcvlossAvg',"cvL1","cvL2","cvL3"]
    best_val_log = os.path.join(str(out_dir), 'best_val_log.xlsx')
    df = pd.read_excel(best_val_log) if os.path.exists(best_val_log) else pd.DataFrame(columns=columns)
    
    #==== ── CLIP ──────────────────────────────────
    print("Loading CLIP ...")
    clip_model, preprocess = clip.load("./ViT-B-32.pt", device=conf['DEVICE'])
    clip_model.eval()

    #==== ── Dataset ───────────────────────────────
    full_ds = FeatureDataset(conf['IMAGE_FOLDER'] , conf['FEATURE_FOLDER'] , preprocess)
    n_val   = max(1, int(len(full_ds) * conf['VAL_SPLIT'] ))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val],generator=torch.Generator().manual_seed(conf['SEED']))
    
    train_loader = DataLoader(train_ds, batch_size=conf['BATCH_SIZE'] , shuffle=True,
                              num_workers=conf['NUM_WORKERS'] , pin_memory=(conf['DEVICE']  != "cpu"))
    val_loader   = DataLoader(val_ds,   batch_size=conf['BATCH_SIZE'], shuffle=False,
                              num_workers=conf['NUM_WORKERS'] , pin_memory=(conf['DEVICE']  != "cpu"))
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    # ==== model Student: same architecture, init from pretrained Phi ──
    student = Phi_Student(conf['INPUT_DIM'] , conf['HIDDEN_DIM'] , conf['OUTPUT_DIM'] , conf['PHI_DROPOUT'])
    hooks   = FeatureHooks(student,conf['DIST_APPLY_AT_LAYER_OUT'])
    
    print("Loading pretrained Phi weights from SEARLE ...")
    dsrc = torch.load("searle_phi_model.pth", map_location="cpu")
    student = prepare_weights(student, dsrc, transfer_map)
    student.to(conf['DEVICE'])
    assert conf['DEVICE'].startswith(next(student.parameters()).device.type), f"Model is not loaded in {conf['DEVICE']}"
    print("  Pretrained weights loaded successfully.")

    # Free the hub model — weights are already copied into student
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # ── Optimiser & scheduler ─────────────────
    optimizer = torch.optim.AdamW(student.parameters(), lr=float(conf['LR']) , weight_decay=float(conf['WEIGHT_DECAY']) )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=conf['EPOCHS'] , eta_min=1e-7)

    min_val_loss = float("inf")

    #[OP]:  ────────────────────────────────────────────── Training loop ────────────────────────────────────────────────
    print(f"\nFine-tuning for {conf['EPOCHS'] } epochs  |  "
          f"noise sigma ~ U({conf['SIGMA_MIN'] }, {conf['SIGMA_MAX'] }), clean_prob={conf['CLEAN_PROB'] }\n")

    for epoch in range(1, conf['EPOCHS']  + 1):
        total_loss=0
        student.train()
        running = {"L1": 0.0, "L2": 0.0, "L3": 0.0, "total": 0.0}
        n = 0

        pbar = tqdm(train_loader,
                    desc=f"Epoch {epoch}/{conf['EPOCHS'] }  [sigma~U({conf['SIGMA_MIN'] },{conf['SIGMA_MAX'] })]",
                    ncols=130)

        for images, t_l1, t_l2, t_out in pbar:
            images = images.to(conf['DEVICE'] )   # (B, C, H, W) clean
            t_l1   = t_l1.to(conf['DEVICE'] )
            t_l2   = t_l2.to(conf['DEVICE'] )
            t_out  = t_out.to(conf['DEVICE'] )
            bs     = images.size(0)

            # Per-image random sigma then noise in image space
            sigmas       = get_sigma(bs, conf['DEVICE'],conf, epoch)
            noisy_images = add_image_noise(images, sigmas)

            # CLIP encodes the noisy image
            with torch.no_grad():
                feats = clip_model.encode_image(noisy_images).float()
                feats = feats / feats.norm(dim=-1, keepdim=True)

            # Student forward (hooks capture layer1 and layer2)
            s_out = student(feats)

            # Multi-level cosine distillation losses
            L1   = cosine_dist(t_l1, hooks.layer1)
            L2   = cosine_dist(t_l2, hooks.layer2)
            L3   = cosine_dist(t_out, s_out)
            loss = conf['LAMBDA_L1']  * L1 + conf['LAMBDA_L2']  * L2 + conf['LAMBDA_OUT']  * L3

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), conf['GRAD_CLIP'] )
            optimizer.step()

            running["L1"]    += L1.item()    * bs
            running["L2"]    += L2.item()    * bs
            running["L3"]    += L3.item()    * bs
            running["total"] += loss.item()  * bs
            n += bs

            pbar.set_postfix({
                "loss": f"{running['total']/n:.4f}",
                "L1":   f"{running['L1']/n:.4f}",
                "L2":   f"{running['L2']/n:.4f}",
                "L3":   f"{running['L3']/n:.4f}",
            })
        total_loss += loss.item() 
        scheduler.step()

        # ── Validation (clean) ────────────────
        val_m = evaluate(val_loader, student, hooks, clip_model,conf)
        print(
            f"  [Val]  total={val_m['total']:.4f}  "
            f"L1={val_m['L1']:.4f}  L2={val_m['L2']:.4f}  L3={val_m['L3']:.4f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )
        
        val_m = [val / len(val_loader) for val in val_m.values()] 
        avg_loss = total_loss / len(train_loader)
        
        
        row_data = [epoch, avg_loss, *val_m]
        new_row_df = {key:[val] for key,val in zip(columns,row_data)}
        new_row_df = pd.DataFrame(new_row_df)
        df = pd.concat([df, new_row_df], ignore_index=True)
        df.to_excel(best_val_log, index=False)

        # ── Checkpoints ───────────────────────
        vl = row_data[2]
        if vl < min_val_loss:
            min_val_loss = vl 
            bestModel = os.path.join(out_dir,'best_stu_phi.pt')
            save_checkpoint(str(bestModel), epoch, student, optimizer, min_val_loss)
        elif epoch % 5 == 0 and epoch >= 10 or epoch + 1 == conf['EPOCHS']:
            saveModel = os.path.join(out_dir,f'ckpt_n{epoch}.pth')
            save_checkpoint(str(saveModel), epoch, student, optimizer, vl)
                        
        print(f"\nDone.  Best val loss: {min_val_loss:.4f}")
    



if __name__ == "__main__":
    stream = open("_config.yaml", 'r')
    conf = yaml.safe_load(stream)
    random.seed(conf['SEED'])
    torch.manual_seed(conf['SEED'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(conf['SEED'])
    
    # Convert:
    # ["layers.0 -> layers.3", ...]
    transfers = conf['WEGHT_TRANSFER']
    transfer_map = {}
    for item in transfers:
        left, right = item.split("->")
        left = left.strip()
        right = right.strip()
        transfer_map[right] = left 
    conf['WEGHT_TRANSFER'] = transfer_map
    
    netName = "robust_searle"
    prefix   = datetime.now()
    prefix   = prefix.strftime("%H-%M@%d-%m")
    prefix   = netName + '_' + 'Time' + prefix + 'Date'
    rootPath = conf['OUTPUT_DIR'];
    is_dir   = os.path.exists(rootPath)
    if not is_dir: os.mkdir(rootPath)
    saveModelPath = os.path.join(rootPath, prefix) #[rootPath, prefix]
    out_dir = Path(saveModelPath)
    out_dir.mkdir(exist_ok=True, parents=True)
    main(conf,out_dir)