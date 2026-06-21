# app.py
import gradio as gr
from diffusion_pipeline import DiffusionGenerator
from content_filter import check_safety
from watermark import embed_watermark, extract_watermark
from utils import generate_seed, save_image_with_metadata
import PIL

# Initialize the generator
generator = DiffusionGenerator()

def generate_and_process(
    prompt,
    negative_prompt,
    num_steps,
    guidance,
    seed_str,
    embed_watermark_flag
):
    # Parse seed; if empty or invalid, use -1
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
    
    # 2. Safety check
    is_safe, concepts = check_safety(image)
    if not is_safe:
        return None, f"❌ Unsafe content detected: {concepts}", used_seed
    
    # 3. Watermark
    if embed_watermark_flag:
        image = embed_watermark(image)
    
    # (optional) Save
    # save_image_with_metadata(image, prompt, used_seed)
    
    return image, "✅ Generation successful", used_seed

# Build the Gradio interface – simplified
with gr.Blocks(title="Diffusion + Watermark", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎨 Diffusion Image Generator with Invisible Watermarking
    Generate images from text prompts. Every generated image is checked for safety and optionally watermarked.
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            prompt_input = gr.Textbox(label="Prompt", placeholder="A cat wearing a hat", lines=2)
            negative_input = gr.Textbox(label="Negative Prompt (optional)", placeholder="blurry, ugly", lines=1)
            with gr.Row():
                num_steps = gr.Slider(10, 50, value=30, step=1, label="Steps")
                guidance = gr.Slider(1, 15, value=7.5, step=0.5, label="Guidance Scale")
            # Use Textbox for seed (avoids Number component bug)
            seed_input = gr.Textbox(label="Seed (-1 for random)", value="-1", max_lines=1)
            watermark_check = gr.Checkbox(label="Embed Watermark", value=True)
            generate_btn = gr.Button("Generate", variant="primary")
        with gr.Column(scale=1):
            output_image = gr.Image(label="Generated Image", type="pil")
            status_text = gr.Textbox(label="Status", interactive=False)
            seed_output = gr.Number(label="Used Seed", interactive=False)
    
    # No watermark extraction accordion for now – can be added later
    
    gr.Markdown("""
    **Ethical Note:** This tool includes a safety filter and watermarking to promote responsible use. 
    Please avoid generating harmful or explicit content.
    """)

    # Events
    generate_btn.click(
        fn=generate_and_process,
        inputs=[prompt_input, negative_input, num_steps, guidance, seed_input, watermark_check],
        outputs=[output_image, status_text, seed_output]
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=7860)