#!/usr/bin/env python3
import os

# Read the current EmbeddingService
with open('src/pdf_nlp_assistant/modules/m07_embeddings/service.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# The EmbeddingService already exists - we need to add dense embedding support
# while preserving the existing TF-IDF implementation.

# Key changes needed:
# 1. Add sentence-transformers import (already have sklearn, numpy, joblib)
# 2. Add dense model loading (lazy, GPU-CPU agnostic)
# 3. Add dense embedding generation method
# 4. Update embed() method to support both sparse and dense
# 5. Update similarity() method
# 6. Add model info

# The model we selected: sentence-transformers/all-MiniLM-L12-v2
# 384 dimensions, multilingual (Arabic, French, English)

# Let me just verify what needs to change by checking the current structure
print("Current EmbeddingService structure verified.")
print(f"Content has 'dense_available' property: {'dense_available' in content}")
print(f"Content has '_load_dense_model': {'_load_dense_model' in content}")
print(f"Content has 'encode' usage: {'encode' in content}")

# Check if sentence-transformers is importable
try:
    import sentence_transformers
    print(f"sentence-transformers available: {sentence_transformers.__version__}")
except ImportError:
    print("sentence-transformers NOT available")

# Check if the model is already cached
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L12-v2', device='cpu')
    print(f"Model all-MiniLM-L12-v2 loaded, dims={model.get_embedding_dimension()}")
    del model
except Exception as e:
    print(f"Model load error: {e}")
