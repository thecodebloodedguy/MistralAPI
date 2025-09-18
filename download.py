from huggingface_hub import snapshot_download
from pathlib import Path
import os

mistral_models_path = os.path.join(os.getcwd(), 'mistral_models', '7B-Instruct-v0.3')
os.makedirs(mistral_models_path, exist_ok=True)

snapshot_download(repo_id="mistralai/Mistral-7B-Instruct-v0.3", allow_patterns=["params.json", "consolidated.safetensors", "tokenizer.model.v3"], local_dir=mistral_models_path)
