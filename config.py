import os
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent

#Configuration for normal image prediction
MODEL_PATH = BASE_DIR / "dl_models" / "custom_cnn.keras"
print(f"Model path: {MODEL_PATH}")
LAST_CONV_LAYER_NAME = "conv2d_35"
IMAGE_SIZE = (32, 32)
