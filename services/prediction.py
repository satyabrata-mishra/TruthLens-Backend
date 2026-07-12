import gc
import threading
import numpy as np
import tensorflow as tf
from config import (
    NORMAL_MODEL_PATH,
    PREMIUM_MODEL_PATH,
    NORMAL_LAST_CONV,
    NORMAL_IMAGE_SIZE,
    PREMIUM_IMAGE_SIZE
)
from utils.image_utils import decode_and_preprocess_image, apply_gradcam_overlay

class PredictionService:
    normal_model = None
    premium_interpreter = None
    premium_input_details = None
    premium_output_details = None
    
    # Thread-safety lock for model loading transitions
    _lock = threading.Lock()

    @classmethod
    def _clear_memory(cls):
        """Private helper to discard cached model references, clear the Keras session, and run GC."""
        print("Lazy Loader: Unloading cached models and clearing TensorFlow session...")
        cls.normal_model = None
        cls.premium_interpreter = None
        cls.premium_input_details = None
        cls.premium_output_details = None
        
        # Clear global state/session in Keras backend and collect garbage
        tf.keras.backend.clear_session()
        gc.collect()
        print("Lazy Loader: Memory cleared successfully.")

    @classmethod
    def _load_normal(cls):
        """Private helper to load and warm up the normal model (Custom CNN)."""
        print(f"Lazy Loader: Loading normal model from '{NORMAL_MODEL_PATH}'...")
        cls.normal_model = tf.keras.models.load_model(NORMAL_MODEL_PATH)
        
        # Compile and warm up model using a dummy tensor
        _ = cls.normal_model(tf.zeros((1,) + NORMAL_IMAGE_SIZE + (3,)))
        print("Lazy Loader: Normal model warmed up and cached.")

    @classmethod
    def _load_premium(cls):
        """Private helper to load and warm up the premium model (EfficientNet-B0 TFLite)."""
        print(f"Lazy Loader: Loading premium TFLite model from '{PREMIUM_MODEL_PATH}'...")
        cls.premium_interpreter = tf.lite.Interpreter(model_path=PREMIUM_MODEL_PATH)
        cls.premium_interpreter.allocate_tensors()
        cls.premium_input_details = cls.premium_interpreter.get_input_details()
        cls.premium_output_details = cls.premium_interpreter.get_output_details()
        
        # Warmup TFLite interpreter using dummy input tensor
        dummy_input = np.zeros((1,) + PREMIUM_IMAGE_SIZE + (3,), dtype=np.float32)
        cls.premium_interpreter.set_tensor(cls.premium_input_details[0]['index'], dummy_input)
        cls.premium_interpreter.invoke()
        print("Lazy Loader: Premium TFLite model warmed up and cached.")

    @classmethod
    def ensure_model_loaded(cls, model_key: str):
        """
        Thread-safe method that ensures only the requested model is in memory.
        Unloads other models first if a swap is required.
        """
        if model_key == "normal":
            # Direct return if model is already loaded (avoid lock overhead)
            if cls.normal_model is not None:
                return
            with cls._lock:
                # Double-check inside lock
                if cls.normal_model is not None:
                    return
                cls._clear_memory()
                cls._load_normal()
        elif model_key == "premium":
            # Direct return if model is already loaded (avoid lock overhead)
            if cls.premium_interpreter is not None:
                return
            with cls._lock:
                # Double-check inside lock
                if cls.premium_interpreter is not None:
                    return
                cls._clear_memory()
                cls._load_premium()
        else:
            raise ValueError(f"Unknown model key: {model_key}")

    @classmethod
    def clear_models(cls):
        """Public method to clear all model memory cache (used on application shutdown)."""
        with cls._lock:
            cls._clear_memory()

    @classmethod
    def predict_and_explain(cls, model_key: str, file_bytes: bytes):
        """
        Loads the requested model lazily (thread-safe), runs prediction,
        and constructs the base64 heatmap response.
        Returns: (label, confidence, heatmap_base64, png_bytes)
        """
        # Ensure correct model is cached in memory
        cls.ensure_model_loaded(model_key)
        
        if model_key == "normal":
            target_size = NORMAL_IMAGE_SIZE
        else:
            target_size = PREMIUM_IMAGE_SIZE

        # Decode and preprocess the uploaded image bytes
        original_rgb, img_array = decode_and_preprocess_image(file_bytes, target_size)
        
        if model_key == "normal":
            img_tensor = tf.convert_to_tensor(img_array)
            with tf.GradientTape() as tape:
                # Custom CNN sequential execution
                x = img_tensor
                last_conv_layer_output = None
                for layer in cls.normal_model.layers:
                    try:
                        x = layer(x, training=False)
                    except TypeError:
                        x = layer(x)
                        
                    if layer.name == NORMAL_LAST_CONV:
                        last_conv_layer_output = x
                        tape.watch(last_conv_layer_output)
                        
                # Get the sigmoid probability (first element of final dense layer output)
                prob_tensor = x[:, 0]
                probability = float(prob_tensor.numpy()[0])
                
                # Reconstruct the raw log-odds logit to avoid vanishing gradients
                logit_tensor = tf.math.log(prob_tensor / (1.0 - prob_tensor + 1e-10))
                
                # Select target logit direction based on predicted class
                if probability >= 0.5:
                    class_channel = logit_tensor
                else:
                    class_channel = -logit_tensor
                    
            # Compute gradients of class_channel w.r.t last_conv_layer_output
            grads = tape.gradient(class_channel, last_conv_layer_output)
            if grads is None:
                raise RuntimeError("Gradients could not be computed for Grad-CAM.")
                
            # Pool the gradients across batch, width, and height dimensions
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            
            # Perform weighted sum of activations
            last_conv_layer_output_val = last_conv_layer_output[0]
            heatmap = last_conv_layer_output_val @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            
            # Apply ReLU (keep only positive values)
            heatmap = tf.maximum(heatmap, 0)
            
            # Normalize heatmap safely (avoid zero-division if max value is 0)
            heatmap_max = tf.math.reduce_max(heatmap)
            if heatmap_max > 1e-12:
                heatmap_np = (heatmap / heatmap_max).numpy()
            else:
                heatmap_np = tf.zeros_like(heatmap).numpy()
                
            # Determine prediction label and confidence
            label = "AI Generated" if probability >= 0.5 else "Real"
            confidence = float(probability if probability >= 0.5 else 1.0 - probability)
            
        else:
            # TFLite model prediction
            # Set input tensor
            cls.premium_interpreter.set_tensor(cls.premium_input_details[0]['index'], img_array)
            # Run inference
            cls.premium_interpreter.invoke()
            
            # Get output probability
            probability = float(cls.premium_interpreter.get_tensor(cls.premium_output_details[0]['index'])[0][0])
            
            # Extract block7a activation maps (Index 640)
            activations = cls.premium_interpreter.get_tensor(640)
            
            # Compute mean activation map across channels
            heatmap = np.mean(activations[0], axis=-1)
            heatmap = np.maximum(heatmap, 0)
            
            heatmap_max = np.max(heatmap)
            if heatmap_max > 1e-12:
                heatmap_np = heatmap / heatmap_max
            else:
                heatmap_np = np.zeros_like(heatmap)
                
            # Determine prediction label and confidence
            label = "AI Generated" if probability >= 0.5 else "Real"
            confidence = float(probability if probability >= 0.5 else 1.0 - probability)
            
        # Blend the heatmap overlay with the original image
        heatmap_base64, png_bytes = apply_gradcam_overlay(original_rgb, heatmap_np, alpha=0.4)
        
        return label, confidence, heatmap_base64, png_bytes
