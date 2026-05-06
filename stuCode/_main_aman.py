"""
Multi-level feature distillation fine-tuner for Phi (noise-robust version).

- Student is initialised from the pretrained SEARLE Phi weights, then fine-tuned.
- Noise is added in IMAGE TENSOR space (after CLIP preprocessing, before encoding),
  so CLIP itself sees the noisy image.
- Noise sigma is sampled per-image from Uniform(0.0, 0.4) each forward pass,
  with a 15% chance of sigma=0 (clean anchor pass).

Usage (Windows, Command Prompt):
    conda activate searle
    python train_phi_distill.py
"""

import os
import random
from pathlib import Path

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_FOLDER    = "D:/CIRCO/COCO2017_unlabeled/unlabeled2017"
FEATURE_FOLDER  = "phi_per_image"
OUTPUT_DIR      = "phi_distill_checkpoints"

SEARLE_DIR      = "D:/SEARLE-main"      # path passed to torch.hub.load

BATCH_SIZE      = 128
EPOCHS          = 10
VAL_SPLIT       = 0.05
SEED            = 42

# ── Noise ─────────────────────────────────────
SIGMA_MIN       = 0.0
SIGMA_MAX       = 0.4
CLEAN_PROB      = 0.15   # fraction of images that get sigma=0 (clean anchor)

# ── Loss weights ──────────────────────────────
LAMBDA_L1       = 0.3    # layer-1 cosine distillation
LAMBDA_L2       = 0.3    # layer-2 cosine distillation
LAMBDA_OUT      = 1.0    # output cosine distillation

# ── Phi architecture (must match SEARLE) ──────
INPUT_DIM       = 512
HIDDEN_DIM      = 2048
OUTPUT_DIM      = 512
PHI_DROPOUT     = 0.5

# ── Optimiser ─────────────────────────────────
LR              = 1e-5   # lower than from-scratch (1e-4) to preserve pretrained weights
WEIGHT_DECAY    = 0.01
GRAD_CLIP       = 1.0

NUM_WORKERS     = 0      # must be 0 on Windows
SAVE_EVERY      = 2
# ─────────────────────────────────────────────


# ─────────────────────────────────────────────
# Phi model
# ─────────────────────────────────────────────
class Phi(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),   # 0
            nn.GELU(),                           # 1  <- layer1 hook
            nn.Dropout(dropout),                 # 2
            nn.Linear(hidden_dim, hidden_dim),   # 3
            nn.GELU(),                           # 4  <- layer2 hook
            nn.Dropout(dropout),                 # 5
            nn.Linear(hidden_dim, output_dim),   # 6
        )

    def forward(self, x):
        return self.layers(x)


# ─────────────────────────────────────────────
# Hook container
# ─────────────────────────────────────────────
class FeatureHooks:
    def __init__(self, model: Phi):
        self.layer1 = None
        self.layer2 = None
        model.layers[1].register_forward_hook(self._hook(1))
        model.layers[4].register_forward_hook(self._hook(4))

    def _hook(self, idx):
        def fn(_, __, output):
            if idx == 1:
                self.layer1 = output
            else:
                self.layer2 = output
        return fn


# ─────────────────────────────────────────────
# Noise helpers
# ─────────────────────────────────────────────
def get_sigma(batch_size: int, device) -> torch.Tensor:
    """
    Per-image sigma sampled from Uniform(SIGMA_MIN, SIGMA_MAX).
    CLEAN_PROB fraction of the batch gets sigma=0 (clean anchor).
    Returns shape (B,).
    """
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
    return (images + noise).clamp(-2.5, 2.5)


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────
class FeatureDataset(Dataset):
    """
    Returns clean CLIP-preprocessed image tensors and teacher activations.
    Noise is injected in the training loop (not here) so sigma varies per pass.
    """

    def __init__(self, image_folder: str, feature_folder: str, preprocess):
        self.image_folder   = image_folder
        self.feature_folder = feature_folder
        self.preprocess     = preprocess

        pt_files = sorted(f for f in os.listdir(feature_folder) if f.endswith(".pt"))
        valid = []
        for pt in pt_files:
            img_path = os.path.join(image_folder, os.path.splitext(pt)[0] + ".jpg")
            if os.path.isfile(img_path):
                valid.append(pt)
            else:
                print(f"[WARN] No image for {pt}, skipping.")
        self.files = valid
        print(f"Dataset: {len(self.files)} valid samples.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        pt_file   = self.files[idx]
        base_name = os.path.splitext(pt_file)[0]

        data  = torch.load(os.path.join(self.feature_folder, pt_file), map_location="cpu")
        t_l1  = data["layer1"].float()
        t_l2  = data["layer2"].float()
        t_out = data["output"].float()

        img_path     = os.path.join(self.image_folder, base_name + ".jpg")
        image_tensor = self.preprocess(Image.open(img_path).convert("RGB"))

        return image_tensor, t_l1, t_l2, t_out


# ─────────────────────────────────────────────
# Loss
# ─────────────────────────────────────────────
def cosine_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(a, b, dim=-1).mean()


# ─────────────────────────────────────────────
# Checkpoint
# ─────────────────────────────────────────────
def save_checkpoint(path: str, epoch: int, model: Phi,
                    optimizer: torch.optim.Optimizer, val_loss: float):
    torch.save({
        "epoch":     epoch,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "val_loss":  val_loss,
    }, path)


# ─────────────────────────────────────────────
# Validation  (always on clean images — no noise)
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(loader: DataLoader, student: Phi, hooks: FeatureHooks, clip_model) -> dict:
    student.eval()
    totals = {"L1": 0.0, "L2": 0.0, "L3": 0.0, "total": 0.0}
    n = 0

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


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(exist_ok=True, parents=True)

    # ── CLIP ──────────────────────────────────
    print("Loading CLIP ...")
    clip_model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    clip_model.eval()

    # ── Dataset ───────────────────────────────
    full_ds = FeatureDataset(IMAGE_FOLDER, FEATURE_FOLDER, preprocess)
    n_val   = max(1, int(len(full_ds) * VAL_SPLIT))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    # ── Student: same architecture, init from pretrained Phi ──
    student = Phi(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, PHI_DROPOUT).to(DEVICE)
    hooks   = FeatureHooks(student)

    print("Loading pretrained Phi weights from SEARLE ...")
    pretrained, _ = torch.hub.load(
        repo_or_dir=SEARLE_DIR,
        model="searle",
        backbone="ViT-B/32",
        source="local"
    )

    # SEARLE hub may wrap Phi inside a larger object — try both
    try:
        missing, unexpected = student.load_state_dict(pretrained.state_dict(), strict=True)
    except RuntimeError:
        print("  Direct load failed, trying pretrained.phi ...")
        missing, unexpected = student.load_state_dict(pretrained.phi.state_dict(), strict=True)

    assert len(missing) == 0 and len(unexpected) == 0, \
        f"Weight mismatch — missing: {missing}  unexpected: {unexpected}"
    print("  Pretrained weights loaded successfully.")

    # Free the hub model — weights are already copied into student
    del pretrained
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── Optimiser & scheduler ─────────────────
    optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)

    best_val_loss = float("inf")

    # ── Training loop ─────────────────────────
    print(f"\nFine-tuning for {EPOCHS} epochs  |  "
          f"noise sigma ~ U({SIGMA_MIN}, {SIGMA_MAX}), clean_prob={CLEAN_PROB}\n")

    for epoch in range(1, EPOCHS + 1):
        student.train()
        running = {"L1": 0.0, "L2": 0.0, "L3": 0.0, "total": 0.0}
        n = 0

        pbar = tqdm(train_loader,
                    desc=f"Epoch {epoch}/{EPOCHS}  [sigma~U({SIGMA_MIN},{SIGMA_MAX})]",
                    ncols=130)

        for images, t_l1, t_l2, t_out in pbar:
            images = images.to(DEVICE)   # (B, C, H, W) clean
            t_l1   = t_l1.to(DEVICE)
            t_l2   = t_l2.to(DEVICE)
            t_out  = t_out.to(DEVICE)
            bs     = images.size(0)

            # Per-image random sigma then noise in image space
            sigmas       = get_sigma(bs, DEVICE)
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
            loss = LAMBDA_L1 * L1 + LAMBDA_L2 * L2 + LAMBDA_OUT * L3

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), GRAD_CLIP)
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

        scheduler.step()

        # ── Validation (clean) ────────────────
        val_m = evaluate(val_loader, student, hooks, clip_model)
        print(
            f"  [Val]  total={val_m['total']:.4f}  "
            f"L1={val_m['L1']:.4f}  L2={val_m['L2']:.4f}  L3={val_m['L3']:.4f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        # ── Checkpoints ───────────────────────
        vl = val_m["total"]
        save_checkpoint(str(out_dir / "phi_last.pt"),  epoch, student, optimizer, vl)
        if vl < best_val_loss:
            best_val_loss = vl
            save_checkpoint(str(out_dir / "phi_best.pt"), epoch, student, optimizer, vl)
            print(f"  New best val loss: {best_val_loss:.4f}")
        if epoch % SAVE_EVERY == 0:
            save_checkpoint(str(out_dir / f"phi_epoch{epoch:03d}.pt"), epoch, student, optimizer, vl)

    print(f"\nDone.  Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints: {out_dir.resolve()}")


if __name__ == "__main__":
    main()