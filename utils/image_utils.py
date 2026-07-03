import base64
import numpy as np
import cv2
from config import IMAGE_SIZE

def decode_and_preprocess_image(file_bytes: bytes):
    """
    Decodes uploaded image bytes, converts BGR to RGB, and generates a preprocessed,
    resized numpy array ready for CNN input.
    """
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Uploaded file is not a valid image format.")
        
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    original_rgb = img_rgb.copy()
    
    img_resized = cv2.resize(img_rgb, IMAGE_SIZE)
    img_resized = img_resized.astype(np.float32) / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)
    
    return original_rgb, img_resized

def apply_gradcam_overlay(original_rgb: np.ndarray, heatmap_np: np.ndarray, alpha: float = 0.4):
    """
    Overlays a normalized Grad-CAM heatmap (values 0-1) onto the original image.
    Returns a tuple of (base64_data_uri, raw_png_bytes).
    """
    # Resize heatmap to match original image size
    heatmap_resized = cv2.resize(heatmap_np, (original_rgb.shape[1], original_rgb.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    
    # applyColorMap outputs a BGR image
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Convert original RGB image back to BGR for CV2 blending
    original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    
    # Blend original image (1 - alpha) and heatmap (alpha)
    superimposed_bgr = cv2.addWeighted(original_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0)
    
    # Encode superimposed image to PNG bytes in memory
    _, buffer = cv2.imencode('.png', superimposed_bgr)
    png_bytes = buffer.tobytes()
    
    # Base64 encode
    encoded_img = base64.b64encode(png_bytes).decode('utf-8')
    heatmap_base64 = f"data:image/png;base64,{encoded_img}"
    
    return heatmap_base64, png_bytes
