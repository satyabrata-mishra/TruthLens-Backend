# TruthLens Backend API

A high-performance, modular FastAPI backend for **TruthLens**—an AI image generation detection platform. The service leverages TensorFlow deep learning models to predict whether an image is AI-generated or real, providing visual Explainable AI (XAI) heatmap visualizations using Grad-CAM.

---

## Author
This project is developed and maintained by **Satyabrata Mishra**.

---

## Features

- **Dual-Model Inference**:
  - **Normal Model**: Executes a custom CNN model on `32x32` pixel inputs.
  - **Premium Model**: Executes a state-of-the-art EfficientNet-B0 model on `224x224` pixel inputs.
- **Explainable AI (Grad-CAM)**: 
  - Generates Grad-CAM visual heatmaps highlighting the exact feature areas (e.g. artifacts, textures) that influenced the model's prediction.
  - Resolves vanishing sigmoid gradients using dynamic log-odds logit backpropagation.
  - Switches backpropagation target dynamics depending on whether the image is classified as Real or AI-generated.
- **Memory Optimization (Lazy Loading)**:
  - Startup initializes with **zero** models cached, enabling instant startup times.
  - Models are loaded into memory lazily (only when their respective endpoint is hit).
  - Actively clears the previous model from memory, runs `tf.keras.backend.clear_session()`, and invokes `gc.collect()` when swapping models. Only one model exists in RAM at any point.
  - Loading processes are fully thread-safe using a double-checked locking mechanism.
- **Flexible Response Formats**:
  - Default JSON response containing prediction labels, confidence scores, and a base64-encoded PNG heatmap URI.
  - Raw image response (returns PNG file bytes directly) when appending `?image=true` to prediction URLs (enables instant preview in tools like Postman).

---

## Project Structure

```
backend/
├── main.py                  # Entrypoint: sets up FastAPI, CORS, lifespans, and registers routers
├── config.py                # Configuration: centralizes model paths, layer names, and resolutions
├── README.md                # Project documentation
├── pyproject.toml           # Project dependencies & package configurations
├── dl_models/               # Deep learning models directory
│   ├── custom_cnn.keras     # Custom CNN model (Normal API)
│   └── efficientnetb0.keras # EfficientNet-B0 model (Premium API)
├── routers/
│   ├── __init__.py
│   └── predict.py           # HTTP Routing: defines /normal & /premium endpoints
├── services/
│   ├── __init__.py
│   └── prediction.py        # Business logic: manages lazy loading & Grad-CAM execution
└── utils/
    ├── __init__.py
    └── image_utils.py       # OpenCV helpers: image decoding, scaling, and colormap overlays
```

---

## Setup & Installation

This project utilizes `uv` for fast dependency and virtual environment management.

### 1. Install Dependencies
Initialize and sync the virtual environment:
```powershell
uv sync
```

### 2. Run the Application
Run the application using the local virtual environment interpreter:
```powershell
& .venv\Scripts\python.exe main.py
```
Or run directly using `uv`:
```powershell
uv run python main.py
```
The server will start on `http://localhost:8000`.

---

## API Documentation

Once the server is running, visit **`http://localhost:8000/docs`** in your browser to view the interactive OpenAPI/Swagger documentation.

### Endpoints

#### 1. Normal Model Prediction
- **Endpoint**: `POST /api/predict/normal`
- **Request Body**: `multipart/form-data` with key `file` (image file)
- **Query Parameter**: `image: bool = false` (Set `true` to return the raw PNG heatmap image)

#### 2. Premium Model Prediction
- **Endpoint**: `POST /api/predict/premium`
- **Request Body**: `multipart/form-data` with key `file` (image file)
- **Query Parameter**: `image: bool = false` (Set `true` to return the raw PNG heatmap image)
