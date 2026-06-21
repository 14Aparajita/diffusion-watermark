# app.py
import os
os.environ["GRADIO_API_OPEN"] = "false"   # disable API endpoint

import gradio as gr
from diffusion_pipeline import DiffusionGenerator
from content_filter import check_safety
from watermark import embed_watermark
from utils import generate_seed

# Initialize the generator once
generator = DiffusionGenerator()

def generate_and_process(prompt, negative_prompt, num_steps, guidance, seed_str, embed_watermark_flag):
    """
    Core generation function called by Gradio.
    """
    # Parse seed
    try:
        seed = int(seed_str.strip()) if seed_str.strip() else -1
    except ValueError:
        seed = -1

    if seed == -1:
        seed = generate_seed()
    
    # 1. Generate image
    image, used_seed = generator.generate(
        prompt, negative_prompt, num_steps, guidance, seed
    )
    
    # 2. Safety filter
    is_safe, concepts = check_safety(image)
    if not is_safe:
        return None, f"❌ Unsafe content: {concepts}", used_seed
    
    # 3. Embed watermark (if enabled)
    if embed_watermark_flag:
        image = embed_watermark(image)
    
    return image, "✅ Generation successful", used_seed

# Define the input and output components
inputs = [
    gr.Textbox(label="Prompt", lines=2, placeholder="e.g. a cat wearing a hat"),
    gr.Textbox(label="Negative Prompt", lines=1, placeholder="blurry, ugly"),
    gr.Slider(10, 50, value=30, step=1, label="Steps"),
    gr.Slider(1, 15, value=7.5, step=0.5, label="Guidance Scale"),
    gr.Textbox(label="Seed ( -1 for random )", value="-1", max_lines=1),
    gr.Checkbox(label="Embed Watermark", value=True)
]

outputs = [
    gr.Image(label="Generated Image", type="pil"),
    gr.Textbox(label="Status"),
    gr.Number(label="Used Seed")
]

# Create the Interface
demo = gr.Interface(
    fn=generate_and_process,
    inputs=inputs,
    outputs=outputs,
    title="🎨 Diffusion Image Generator + Invisible Watermark",
    description="Generate high‑quality images from text. Each image is safety‑checked and optionally watermarked.",
    examples=[
        ["a cat", "", 30, 7.5, "-1", True],
        ["a beautiful sunset over mountains, digital art", "", 30, 7.5, "-1", True],
        ["steampunk city floating in clouds", "blurry, dark", 40, 8.0, "-1", True]
    ]
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)