# app.py
import gradio as gr
import numpy as np
from PIL import Image as PILImage
from diffusion_pipeline import DiffusionGenerator
from content_filter import check_safety
from watermark import embed_watermark, extract_watermark
from utils import generate_seed, save_image_with_metadata

generator = DiffusionGenerator()


def generate_and_process(
    prompt,
    negative_prompt,
    num_steps,
    guidance,
    seed,
    embed_watermark_flag
):
    if seed == -1:
        seed = generate_seed()

    # 1. Generate image
    image, used_seed = generator.generate(
        prompt, negative_prompt, num_steps, guidance, seed
    )

    # 1b. Normalize to PIL.Image (safe for check_safety)
    if isinstance(image, np.ndarray):
        image = PILImage.fromarray(image)
    elif isinstance(image, (list, tuple)) and len(image) > 0:
        image = image[0]
        if isinstance(image, np.ndarray):
            image = PILImage.fromarray(image)

    # 2. Content filter
    is_safe, concepts = check_safety(image)
    if not is_safe:
        return None, f"❌ Unsafe content detected: {concepts}", used_seed

    # 3. Watermarking
    if embed_watermark_flag:
        image = embed_watermark(image)

    # 4. Save (optional)
    # save_image_with_metadata(image, prompt, used_seed)

    return image, "✅ Generation successful", used_seed


def extract_watermark_from_upload(uploaded_image):
    if uploaded_image is None:
        return "No image uploaded."
    extracted = extract_watermark(uploaded_image)
    if extracted:
        return f"Extracted watermark: {extracted}"
    else:
        return "No watermark detected."


# Gradio Interface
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
            seed_input = gr.Number(value=-1, label="Seed (-1 for random)", precision=0)
            watermark_check = gr.Checkbox(label="Embed Watermark", value=True)
            generate_btn = gr.Button("Generate", variant="primary")
        with gr.Column(scale=1):
            output_image = gr.Image(label="Generated Image", type="pil")
            status_text = gr.Textbox(label="Status", interactive=False)
            seed_output = gr.Number(label="Used Seed", interactive=False)

    with gr.Accordion("🔍 Watermark Extraction", open=False):
        with gr.Row():
            uploaded_image = gr.Image(label="Upload image to check watermark", type="pil")
            extract_btn = gr.Button("Extract Watermark")
            extracted_result = gr.Textbox(label="Watermark Info")

    # Events
    generate_btn.click(
        fn=generate_and_process,
        inputs=[prompt_input, negative_input, num_steps, guidance, seed_input, watermark_check],
        outputs=[output_image, status_text, seed_output]
    )
    extract_btn.click(
        fn=extract_watermark_from_upload,
        inputs=uploaded_image,
        outputs=extracted_result
    )

    gr.Markdown("""
    **Ethical Note:** This tool includes a safety filter and watermarking to promote responsible use.
    Please avoid generating harmful or explicit content.
    """)

if __name__ == "__main__":
    demo.launch(share=False, server_name="0.0.0.0")