import os
# Force TensorFlow to CPU-only mode to prevent CUDA/GPU initialization errors in production
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Restrict math libraries to a single thread to prevent CPU thread context-switching overhead
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import tensorflow as tf
# Configure TensorFlow thread pools to use a single thread for operations
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from services.prediction import PredictionService
from routers.predict import router as predict_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load zero models initially (Lazy loading mode)
    print("Application startup: Lazy loading enabled. No models loaded initially.")
    yield
    
    # Cleanup on shutdown
    PredictionService.clear_models()

app = FastAPI(
    title="TruthLens Backend",
    description="Production-ready modular backend API for AI image detection with Grad-CAM explanations.",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=False,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Register routers
app.include_router(predict_router)

@app.get("/")
def read_root():
    """Root URL response describing the backend services."""
    return {
        "status": "TruthLens Backend is running.",
        "app": "Welcome to TruthLens Backend!!!",
        "documentation": "/docs",
    }