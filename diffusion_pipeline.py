# diffusion_pipeline.py
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from config import MODEL_ID, DEVICE
import random

class DiffusionGenerator:
    def __init__(self, model_id=MODEL_ID, device=DEVICE):
        self.device = device
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        # Use DPM++ scheduler for faster/better quality
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        self.pipe = self.pipe.to(device)
        if device == "cuda":
            self.pipe.enable_attention_slicing()
            self.pipe.enable_xformers_memory_efficient_attention()  # optional
    
    def generate(self, prompt, negative_prompt="", num_steps=30, guidance=7.5, seed=None):
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        generator = torch.Generator(self.device).manual_seed(seed)
        
        with torch.autocast(self.device):
            image = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_steps,
                guidance_scale=guidance,
                generator=generator
            ).images[0]
        
        return image, seed