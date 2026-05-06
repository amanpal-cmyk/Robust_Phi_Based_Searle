import os
import torch
import clip
from PIL import Image
from tqdm import tqdm
import sys

# Add the SEARLE repo to the path to import its modules
repo_path = r"D:\BackEnd\Repo"
sys.path.append(repo_path)
from src.data_utils import targetpad_transform

def precompute_features(image_dir, output_path, limit=5000):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load CLIP model
    model, _ = clip.load("ViT-B/32", device=device)
    model = model.float().eval()
    
    preprocess = targetpad_transform(1.25, model.visual.input_resolution)

    # Get image paths
    image_names = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if limit is not None:
        image_names = image_names[:limit]
    print(f"Found {len(image_names)} images. Processing...")

    all_features = []
    processed_names = []

    batch_size = 64
    for i in tqdm(range(0, len(image_names), batch_size)):
        batch_names = image_names[i:i + batch_size]
        images = []
        valid_names = []
        for name in batch_names:
            try:
                img_path = os.path.join(image_dir, name)
                img = Image.open(img_path).convert("RGB")
                img_tensor = preprocess(img)
                images.append(img_tensor)
                valid_names.append(name)
            except Exception as e:
                print(f"Error processing {name}: {e}")
        
        if not images:
            continue
            
        images_tensor = torch.stack(images).to(device)
        
        with torch.no_grad():
            features = model.encode_image(images_tensor).float()
            features /= features.norm(dim=-1, keepdim=True)
            
        all_features.append(features.cpu())
        processed_names.extend(valid_names)

    if not all_features:
        print("No features computed!")
        return
        
    all_features = torch.cat(all_features, dim=0)
    
    # Save embeddings
    torch.save({
        'features': all_features,
        'image_names': processed_names
    }, output_path)
    
    print(f"Saved features for {len(processed_names)} images to {output_path}")

if __name__ == "__main__":
    IMAGE_DIR = r"D:\CIRCO\COCO2017_unlabeled\unlabeled2017"
    OUTPUT_PATH = r"D:\CIRCO\embeddings.pt"
    
    precompute_features(IMAGE_DIR, OUTPUT_PATH, limit=None)
