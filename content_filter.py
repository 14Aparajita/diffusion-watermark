import torch
import numpy as np
from PIL import Image
from transformers import CLIPImageProcessor
from diffusers.pipelines.stable_diffusion import StableDiffusionSafetyChecker

device = "cuda" if torch.cuda.is_available() else "cpu"

safety_checker = StableDiffusionSafetyChecker.from_pretrained(
    "CompVis/stable-diffusion-safety-checker"
).to(device)

feature_extractor = CLIPImageProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)


def _to_tensor(images_list):
    """Convert PIL images -> float tensor (B, 3, H, W) in [0,1]."""
    arr = np.stack([np.array(img.convert("RGB")) for img in images_list])
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return t.to(device=device, dtype=torch.float16)


def check_safety(image):
    """
    image: PIL.Image or list[PIL.Image]
    Returns: (is_safe: bool, concepts: list[bool])
    """
    images_list = [image] if isinstance(image, Image.Image) else list(image)

    # 1) CLIP preprocessing -> clip_input
    clip_input = feature_extractor(
        images=images_list, return_tensors="pt"
    ).pixel_values.to(device=device, dtype=torch.float16)

    # 2) images as float tensor
    image_tensor = _to_tensor(images_list)

    # 3) Call checker with BOTH required args (this fixes the TypeError)
    with torch.no_grad():
        _, has_nsfw_concept = safety_checker(
            clip_input=clip_input,
            images=image_tensor,
        )

    is_safe = not any(bool(x) for x in has_nsfw_concept)
    return is_safe, has_nsfw_concept