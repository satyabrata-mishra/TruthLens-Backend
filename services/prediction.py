import tensorflow as tf
from config import MODEL_PATH, LAST_CONV_LAYER_NAME
from utils.image_utils import decode_and_preprocess_image, apply_gradcam_overlay

class PredictionService:
    normal_model = None
    premium_model = None

    @classmethod
    def load_models(cls):
        """Loads both normal and premium models into memory and warms them up."""
        print("Loading normal and premium models...")
        cls.normal_model = tf.keras.models.load_model(MODEL_PATH)
        cls.premium_model = tf.keras.models.load_model(MODEL_PATH)
        
        # Warmup models
        _ = cls.normal_model(tf.zeros((1, 32, 32, 3)))
        _ = cls.premium_model(tf.zeros((1, 32, 32, 3)))
        print("Models loaded and warmed up successfully.")

    @classmethod
    def clear_models(cls):
        """Cleans up model resources from memory."""
        cls.normal_model = None
        cls.premium_model = None
        print("Models cleared from memory.")

    @classmethod
    def predict_and_explain(cls, model_key: str, file_bytes: bytes):
        """
        Runs step-by-step layer prediction, computes dynamic log-odds logits,
        calculates Grad-CAM gradients, overlays heatmap, and returns outputs.
        Returns: (label, confidence, heatmap_base64, png_bytes)
        """
        if model_key == "normal":
            model = cls.normal_model
        elif model_key == "premium":
            model = cls.premium_model
        else:
            raise ValueError(f"Unknown model key: {model_key}")
            
        if model is None:
            raise RuntimeError(f"Model '{model_key}' is not loaded.")

        # Decode and preprocess the uploaded image bytes
        original_rgb, img_array = decode_and_preprocess_image(file_bytes)
        img_tensor = tf.convert_to_tensor(img_array)
        
        with tf.GradientTape() as tape:
            x = img_tensor
            last_conv_layer_output = None
            for layer in model.layers:
                try:
                    x = layer(x, training=False)
                except TypeError:
                    x = layer(x)
                    
                if layer.name == LAST_CONV_LAYER_NAME:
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
        
        # Blend the heatmap overlay with the original image
        heatmap_base64, png_bytes = apply_gradcam_overlay(original_rgb, heatmap_np, alpha=0.4)
        
        return label, confidence, heatmap_base64, png_bytes
