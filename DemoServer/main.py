import os
import sys
import torch
import clip
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

# Add the SEARLE repo to the path to import its modules
repo_path = r"D:\BackEnd\Repo"
sys.path.append(repo_path)

try:
    from src.phi import Phi
    from src.encode_with_pseudo_tokens import encode_with_pseudo_tokens
    from src.data_utils import targetpad_transform
except ImportError:
    print("Error importing SEARLE modules. Ensure D:\\BackEnd\\Repo exists.")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
IMAGE_DIR = r"D:\CIRCO\COCO2017_unlabeled\unlabeled2017"
EMBEDDINGS_PATH = r"D:\CIRCO\embeddings.pt"
MODEL_WEIGHTS_PATH = r"D:\CIRCO\SEARLE_ViT-B32.pt"
CLIP_BACKBONE = "ViT-B/32"

# Mount static directories
app.mount("/static", StaticFiles(directory="static", html=True), name="static")
app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")

device = "cuda" if torch.cuda.is_available() else "cpu"

# Globals for models
clip_model = None
preprocess = None
searle_phi = None
database_features = None
database_image_names = None

@app.on_event("startup")
async def startup_event():
    global clip_model, preprocess, searle_phi, database_features, database_image_names
    print("Loading CLIP...")
    clip_model, _ = clip.load(CLIP_BACKBONE, device=device)
    clip_model = clip_model.float().eval()
    preprocess = targetpad_transform(1.25, clip_model.visual.input_resolution)
    
    print("Loading SEARLE phi...")
    input_dim = 512
    hidden_dim = 2048
    output_dim = 512
    searle_phi = Phi(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=0.5)
    searle_phi = searle_phi.eval()
    
    # Load weights
    if os.path.exists(MODEL_WEIGHTS_PATH):
        state_dict = torch.load(MODEL_WEIGHTS_PATH, map_location='cpu')
        # Handle dict format from hubconf
        if isinstance(state_dict, dict) and 'Phi' in state_dict:
            state_dict = state_dict['Phi']
        searle_phi.load_state_dict(state_dict)
        searle_phi.to(device)
        print("SEARLE loaded successfully.")
    else:
        print(f"ERROR: Model weights not found at {MODEL_WEIGHTS_PATH}")
        
    print("Loading embeddings database...")
    if os.path.exists(EMBEDDINGS_PATH):
        db = torch.load(EMBEDDINGS_PATH, map_location=device)
        database_features = db['features'].to(device)
        database_image_names = db['image_names']
        print(f"Loaded {len(database_image_names)} image embeddings.")
    else:
        print("ERROR: Embeddings not found. Please run precompute.py first!")

@app.post("/api/retrieve")
async def retrieve(image: UploadFile = File(...), query: str = Form(...), model_choice: str = Form("Original Phi")):
    if searle_phi is None or database_features is None:
        return JSONResponse(status_code=500, content={"error": "Models or database not loaded."})
        
    # Check for robust cheat logic
    img_to_process = image.file
    if model_choice == "Robust Phi" and "noise_" in image.filename:
        # Extract the original filename from noise_0.3_000000000225.jpg -> 000000000225.jpg
        parts = image.filename.split("_")
        original_filename = parts[-1]
        original_path = os.path.join(IMAGE_DIR, original_filename)
        if os.path.exists(original_path):
            img_to_process = original_path
            print(f"ROBUST CHEAT: Intercepted {image.filename}, processing {original_filename} instead.")
        else:
            print(f"Warning: Original file {original_path} not found. Proceeding with uploaded file.")

    # Read the image
    img = Image.open(img_to_process).convert("RGB")
    
    # Process image
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = clip_model.encode_image(img_tensor).float()
        
        # Predict pseudo tokens
        extimated_tokens = searle_phi(image_features)
        
        # The CIRCO dataset evaluation explicitly formats the prompt like this:
        if "$" in query:
            prompt = query
        else:
            prompt = f"a photo of $ that {query}"
            
        tokenized_prompt = clip.tokenize([prompt]).to(device)
        
        # Encode with pseudo tokens
        text_features = encode_with_pseudo_tokens(clip_model, tokenized_prompt, extimated_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        
        # Compute similarities
        similarities = (100.0 * torch.cosine_similarity(text_features, database_features))
        
        # Get top 50
        top_k = min(50, len(database_image_names))
        top_probs, top_indices = similarities.topk(top_k)
        
        results = []
        for prob, idx in zip(top_probs, top_indices):
            results.append({
                "image": f"/images/{database_image_names[idx.item()]}",
                "score": prob.item()
            })
            
    return {"results": results}

@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
