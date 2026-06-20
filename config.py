# config.py
MODEL_ID = "runwayml/stable-diffusion-v1-5"   # or "stabilityai/stable-diffusion-2-1"
DEVICE = "cuda"  # change to "cpu" if you don't have a GPU
WATERMARK_SECRET = "my-secret-key"           # used for watermark embedding
WATERMARK_ALPHA = 0.05                       # embedding strength (0.0–1.0)
SAFETY_CHECKER_ENABLED = True
DEFAULT_NUM_INFERENCE_STEPS = 30
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_SEED = -1  # -1 means random