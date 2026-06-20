# watermark.py
import cv2
import numpy as np
from PIL import Image
from imwatermark import WatermarkEncoder, WatermarkDecoder
from config import WATERMARK_SECRET, WATERMARK_ALPHA

def embed_watermark(image, secret=WATERMARK_SECRET, alpha=WATERMARK_ALPHA):
    """Embed watermark into a PIL image, return watermarked PIL image."""
    encoder = WatermarkEncoder()
    encoder.set_watermark('bytes', secret.encode('utf-8'))
    # Convert PIL to cv2 (BGR)
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    watermarked = encoder.encode(img_cv, 'dwt_dct', alpha=alpha)
    watermarked_pil = Image.fromarray(cv2.cvtColor(watermarked, cv2.COLOR_BGR2RGB))
    return watermarked_pil

def extract_watermark(image):
    """Extract watermark from a PIL image, return secret string or None."""
    decoder = WatermarkDecoder('bytes', 32)  # length in bytes
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    watermark = decoder.decode(img_cv, 'dwt_dct')
    try:
        return watermark.decode('utf-8')
    except:
        return None