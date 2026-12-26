# watermark.py
import cv2
import numpy as np
from PIL import Image
from imwatermark import WatermarkEncoder, WatermarkDecoder
from config import WATERMARK_SECRET

def embed_watermark(image, secret=WATERMARK_SECRET):
    """Embed watermark into a PIL image, return watermarked PIL image."""
    encoder = WatermarkEncoder()
    encoder.set_watermark('bytes', secret.encode('utf-8'))
    # Convert PIL to cv2 (BGR)
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    # NOTE: 'dwtDct' does not accept an 'alpha' argument. Strength is controlled
    # internally by the library's default scales.
    watermarked = encoder.encode(img_cv, 'dwtDct')
    watermarked_pil = Image.fromarray(cv2.cvtColor(watermarked, cv2.COLOR_BGR2RGB))
    return watermarked_pil

def extract_watermark(image, secret=WATERMARK_SECRET):
    """Extract watermark from a PIL image, return secret string or None."""
    # The decoder bit length MUST match the encoded bit length.
    n_bits = len(secret.encode('utf-8')) * 8
    decoder = WatermarkDecoder('bytes', n_bits)
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    watermark = decoder.decode(img_cv, 'dwtDct')
    try:
        return watermark.decode('utf-8')
    except Exception:
        return None