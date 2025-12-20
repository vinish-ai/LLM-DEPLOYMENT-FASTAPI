from pathlib import Path
from optimum.onnxruntime import ORTModelForFeatureExtraction, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer

# Configuration
EMBEDDING_ID = "sentence-transformers/all-MiniLM-L6-v2"
OUTPUT_DIR = Path("/app/models")

def export_and_quantize(do_quantize: bool = False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"--- Exporting Embedding Model: {EMBEDDING_ID} ---")
    emb_path = OUTPUT_DIR / "embedding"
    model_emb = ORTModelForFeatureExtraction.from_pretrained(EMBEDDING_ID, export=True)
    tokenizer_emb = AutoTokenizer.from_pretrained(EMBEDDING_ID)
    
    model_emb.save_pretrained(emb_path)
    tokenizer_emb.save_pretrained(emb_path)

    # 2. Quantize to Int8 if do_quantize is True
    if do_quantize:
        print(f"--- Quantizing {EMBEDDING_ID} to INT8 ---")
        
        # Define the quantization configuration
        # We use AVX512 (common for Intel CPUs). If using Apple Silicon, use .arm64() instead.
        # is_static=False enables Dynamic Quantization (safer for accuracy on Transformers)
        q_config = AutoQuantizationConfig.avx512(is_static=False, per_channel=False)
        
        # Load the quantizer from the newly exported ONNX file
        quantizer = ORTQuantizer.from_pretrained(emb_path, file_name="model.onnx")
        
        # Apply quantization
        # This will generate a new file named 'model_quantized.onnx' in the same directory
        quantizer.quantize(
            save_dir=emb_path,
            quantization_config=q_config,
        )
        print(f"--- Quantization Complete. Output saved to {emb_path} ---")
        # We delete the original FP32 'model.onnx' and rename 'model_quantized.onnx' to 'model.onnx'
        # This forces the loader to use the quantized version by default.
        original_model = emb_path / "model.onnx"
        quantized_model = emb_path / "model_quantized.onnx"
        
        if original_model.exists():
            original_model.unlink()  # Delete the heavy FP32 model
            print("Deleted original FP32 model.")
            
        if quantized_model.exists():
            quantized_model.rename(original_model) # Rename INT8 to 'model.onnx'
            print("Renamed quantized model to model.onnx for default loading.")
            
        print(f"--- Quantization Complete. Optimized model is at {original_model} ---")
        

if __name__ == "__main__":
    export_and_quantize(do_quantize=True)