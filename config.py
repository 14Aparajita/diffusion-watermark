# config.py
import torch
MODEL_ID = "runwayml/stable-diffusion-v1-5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # <-- auto‑detect
WATERMARK_SECRET = "my-secret-key"
WATERMARK_ALPHA = 0.05
SAFETY_CHECKER_ENABLED = True
DEFAULT_NUM_INFERENCE_STEPS = 30
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_SEED = -1