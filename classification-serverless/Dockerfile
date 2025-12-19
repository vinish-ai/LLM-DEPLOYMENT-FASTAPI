# --- Stage 1: Model Export & Optimization ---
FROM python:3.12-slim AS builder

WORKDIR /build

# Install dependencies strictly needed for export
# 'optimum[onnxruntime]' pulls in torch, transformers, onnx, etc.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir optimum[onnxruntime]

# Copy the builder script
COPY builder/ builder/

# Run the export script. This saves models to /build/models (mapped to /app/models in script)
# We override the path in the script or move it after.
RUN mkdir -p /app/models && python builder/model_export.py

# --- Stage 2: Production Runtime ---
FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the optimized model artifacts from the builder stage
COPY --from=builder /app/models /app/models

# Copy application code
COPY app/ app/

# Environment optimizations for serverless
ENV OMP_NUM_THREADS=1
ENV ONNXRUNTIME_EXECUTION_MODE=PARALLEL

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]