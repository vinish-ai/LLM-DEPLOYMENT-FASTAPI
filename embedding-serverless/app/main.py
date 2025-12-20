import os
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoTokenizer, pipeline
from app.schemas import TextInput, EmbeddingOutput
import numpy as np

# Global variables for models (loaded once per container lifecycle)
model = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load models during server startup (Cold Start).
    """
    start_time = time.perf_counter()
    model_dir = "/app/models"
    global model
    
    print("Loading model into memory...")
    # Load Embedder
    try:
        emb_model = ORTModelForFeatureExtraction.from_pretrained(f"{model_dir}/embedding")
        emb_tokenizer = AutoTokenizer.from_pretrained(f"{model_dir}/embedding")
        model["embedder"] = pipeline("feature-extraction", model=emb_model, tokenizer=emb_tokenizer)
    except Exception as e:
        print(f"Failed to load embedder: {e}")

    print(f"Models loaded in {time.perf_counter() - start_time:.4f}s")
    yield

app = FastAPI(title="Serverless Embedding API", lifespan=lifespan)

@app.get("/health")
def health_check():
    """Lightweight health check"""
    return {"status": "ok"}

@app.post("/embed", response_model=EmbeddingOutput)
def generate_embedding(payload: TextInput):
    if "embedder" not in model:
        raise HTTPException(status_code=503, detail="Embedding model not available")
    
    # Run inference
    # mean_pooling is often needed for sentence embeddings if the model doesn't do it automatically.
    # The pipeline returns raw hidden states.
    output = model["embedder"](payload.text)
    token_embeddings = np.array(output[0]) # Shape: (seq_len, hidden_dim)
    sentence_embedding = np.mean(token_embeddings, axis=0).tolist()
    
    return EmbeddingOutput(embedding=sentence_embedding, dimensions=len(sentence_embedding))