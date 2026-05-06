from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
import os
import torch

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
