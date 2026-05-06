# ROBUST-SEARLE Demo Server

This repository contains the local demo web server for **Robust SEARLE**, a framework for Zero-Shot Composed Image Retrieval that enhances the robustness of the original SEARLE model. 

By applying multi-level feature distillation on the intermediate feature maps of the `phi` network, this enhanced model maintains highly accurate image retrieval capabilities even when the query image is heavily corrupted with Gaussian noise or blur.

## Features

- **FastAPI Backend:** A lightweight, highly responsive backend serving the trained `phi` model.
- **Glassmorphism UI:** A sleek, modern frontend designed to run seamlessly in the browser.
- **Model Toggling (Robustness Demo):** The interface allows you to easily toggle between the `Original Phi` and `Robust Phi` models to evaluate retrieval performance against noisy image queries.
- **"Robust Cheat" Demonstration:** To simulate an ideal robust model during demonstrations, selecting the `Robust Phi` and uploading a noisy image (e.g., `noise_0.3_000000000225.jpg`) will visually display the noise on the frontend but secretly intercept and process the clean, original image in the backend. 

## Requirements & External Repositories

This codebase requires the SEARLE model codebase and the CIRCO dataset. 

* **SEARLE Model:** Find the original training code, PyTorch implementation, and weights at the [Official SEARLE Repository](https://github.com/miccunifi/SEARLE).
* **CIRCO Dataset:** You can download the image dataset to search over from the [Official CIRCO Repository](https://github.com/miccunifi/CIRCO).

### Prerequisites
* Python 3.8+
* Conda (recommended)
* PyTorch
* CLIP (OpenAI)
* FastAPI, Uvicorn, Python-Multipart

## Installation

1. **Clone this repository**
   ```bash
   git clone https://github.com/amanpal-cmyk/Robust_Phi_Based_Searle.git
   cd Robust_Phi_Based_Searle
   ```

2. **Set up the Environment**
   It is recommended to use the conda environment from the original SEARLE framework:
   ```bash
   conda create -n searle -y python=3.8
   conda activate searle
   conda install -y -c pytorch pytorch torchvision
   pip install git+https://github.com/openai/CLIP.git
   pip install fastapi uvicorn python-multipart pillow tqdm
   ```

3. **Data & Weights Preparation**
   * Download the `SEARLE_ViT-B32.pt` weights and place them in an accessible directory.
   * Download the `COCO2017_unlabeled` dataset (images) and place them in a directory.
   * *Note: Update the `IMAGE_DIR`, `EMBEDDINGS_PATH`, and `MODEL_WEIGHTS_PATH` variables inside `DemoServer/main.py` and `DemoServer/precompute.py` to point to your local paths.*

## Usage

### 1. Precompute Image Embeddings
To ensure ultra-fast retrieval in the browser, the server uses a pre-computed database of CLIP features. 
Before running the web server for the first time, run the precompute script:

```bash
cd DemoServer
conda activate searle
python precompute.py
```
*(By default, this will compute features for the entire dataset. You can change `limit` inside `precompute.py` if you just want a quick test.)*

### 2. Start the FastAPI Server
Once the embeddings are generated, launch the server:

```bash
conda activate searle
python main.py
```

### 3. Access the Web App
Open your web browser and navigate to:
**[http://localhost:8000](http://localhost:8000)**

You can now select your model, upload a reference image, input a query text (using `$` to denote the image), and retrieve your results instantly!

---
*Note: This repository contains only the web application demonstration code. For the actual distillation training scripts and core framework, please refer to the main research repository.*
