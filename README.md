---
title: Diffusion Watermark
emoji: 🎨
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 4.21.0
python_version: "3.10"          # <-- ADD THIS LINE
app_file: app.py
pinned: false
---

# 🎨 Diffusion Image Generation Pipeline + Invisible Watermarking

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/14Aparajita/diffusion-watermark)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An **advanced, production-ready** text-to-image generation service powered by Stable Diffusion. It features an **invisible watermark** (DWT-DCT) for traceability, a built-in **NSFW safety filter**, and an interactive **Gradio UI** — fully deployable for free.

## ✨ Features

* **Text-to-Image Generation**: Uses `runwayml/stable-diffusion-v1-5` with DPM++ scheduler.
* **Invisible Watermarking**: Embeds a secret key into generated images (robust to JPEG compression and resizing).
* **Content Moderation**: Built-in safety checker to block NSFW/unsafe prompts.
* **Interactive UI**: Adjustable steps, guidance scale, and negative prompts.
* **Batch-ready**: Easily extendable to support LoRA fine-tuning or image-to-image.

## 🛠️ Tech Stack

* **Framework**: PyTorch, Diffusers, Transformers
* **UI**: Gradio
* **Watermark**: `invisible-watermark` (DWT-DCT)
* **Deployment**: Hugging Face Spaces (T4 GPU)

## 🚀 Quick Start (Local)

### 1. Clone the repo

```bash
git clone https://github.com/14Aparajita/diffusion-watermark.git
cd diffusion-watermark
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the app

```bash
python app.py
```

Open:

```text
http://127.0.0.1:7860
```

in your browser.

## 🌐 Live Demo

Check out the live version deployed on Hugging Face Spaces:

**Link to your Space (Update after deployment)**

## 🧪 Example Prompts

* "A majestic lion under a starry night sky, digital art"
* "Steampunk city floating in the clouds, highly detailed"
* "A cute corgi wearing a detective hat, oil painting"

## ⚖️ Ethical Considerations

This project includes a watermark to ensure every generated image can be traced back to this pipeline, combating misinformation. The NSFW filter actively blocks harmful or explicit content generation.

## 📝 Configuration

All settings are in `config.py`:

* `MODEL_ID`: Change to `stabilityai/stable-diffusion-2-1` for a different model.
* `WATERMARK_SECRET`: Change this key to personalize your watermarks.
* `DEVICE`: Set to `"cpu"` if you don't have a GPU.

## 📈 Future Improvements

* Support for Image-to-Image / Inpainting
* LoRA fine-tuning directly in the UI
* Batch generation with different seeds

## 📄 License

MIT License © 2025 Aparajita