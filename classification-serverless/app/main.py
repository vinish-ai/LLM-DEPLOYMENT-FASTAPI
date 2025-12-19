import os
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer, pipeline
from app.schemas import TextInput, ClassificationOutput

# Global variables for models (loaded once per container lifecycle)
model = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load models during server startup (Cold Start).
    """
    start_time = time.perf_counter()
    model_dir = "/app/models"
    
    print("Loading model into memory...")
    global model
    try:
        cls_model = ORTModelForSequenceClassification.from_pretrained(f"{model_dir}/classifier",
                                                                        provider="CPUExecutionProvider")
        cls_tokenizer = AutoTokenizer.from_pretrained(f"{model_dir}/classifier")

        model["classifier"] = pipeline("text-classification", 
                                        model=cls_model, tokenizer=cls_tokenizer, device="cpu")

    except Exception as e:
        print(f"Failed to load classifier: {e}")

    print(f"Models loaded in {time.perf_counter() - start_time:.4f}s")
    yield

app = FastAPI(title="Serverless BERT API", lifespan=lifespan)

@app.get("/health")
def health_check():
    """Lightweight health check"""
    return {"status": "ok"}

@app.post("/classify", response_model=ClassificationOutput)
def classify_text(payload: TextInput):
    if "classifier" not in model:
        raise HTTPException(status_code=503, detail="Classifier model not available")
    
    result = model["classifier"](payload.text)[0]
    return ClassificationOutput(label=result["label"], score=result["score"])