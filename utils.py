# utils.py
import datetime
import random
from PIL import Image
import io
import base64

def generate_seed():
    return random.randint(0, 2**32 - 1)

def save_image_with_metadata(image, prompt, seed, path=None):
    if path is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"outputs/{timestamp}_{seed}.png"
    # Ensure outputs directory exists
    import os
    os.makedirs("outputs", exist_ok=True)
    image.save(path)
    return path

def pil_to_base64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()