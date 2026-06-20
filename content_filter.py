# content_filter.py
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from transformers import AutoFeatureExtractor
import torch
from PIL import Image
from config import DEVICE

# Load safety checker once (can be heavy, but we cache it)
safety_checker = StableDiffusionSafetyChecker.from_pretrained(
    "CompVis/stable-diffusion-safety-checker"
).to(DEVICE)
feature_extractor = AutoFeatureExtractor.from_pretrained(
    "CompVis/stable-diffusion-safety-checker"
)

def check_safety(image):
    """
    Return (is_safe, list_of_nsfw_concepts).
    is_safe is True if no NSFW concept exceeds threshold.
    """
    inputs = feature_extractor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = safety_checker(images=inputs.pixel_values)
    # outputs[0] are the NSFW probabilities per concept
    nsfw_scores = outputs[0]  # shape: (1, num_concepts)
    nsfw_concepts = outputs[1]  # list of concept names
    is_safe = not any(score > 0.5 for score in nsfw_scores[0])
    return is_safe, nsfw_concepts