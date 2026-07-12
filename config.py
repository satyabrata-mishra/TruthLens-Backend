import os

NORMAL_MODEL_PATH = os.getenv("NORMAL_MODEL_PATH", "dl_models/custom_cnn.keras")
PREMIUM_MODEL_PATH = os.getenv("PREMIUM_MODEL_PATH", "dl_models/efficientnetb0.tflite")

NORMAL_LAST_CONV = os.getenv("NORMAL_LAST_CONV", "conv2d_35")
PREMIUM_LAST_CONV = os.getenv("PREMIUM_LAST_CONV", "top_activation")

NORMAL_IMAGE_SIZE = (32, 32)
PREMIUM_IMAGE_SIZE = (224, 224)
