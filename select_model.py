#!/usr/bin/env python3
import sys
sys.path.insert(0, r'C:\Users\USER\Desktop\PDF_NLP_ASSISTANT')

from sentence_transformers import SentenceTransformer
import numpy as np

# Test multilingual MiniLM models
models = [
    'sentence-transformers/all-MiniLM-L6-v2',          # English only
    'sentence-transformers/all-MiniLM-L12-v2',         # Multilingual (100 languages)
    'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',  # Multilingual paraphrase
]

for model_name in models:
    try:
        model = SentenceTransformer(model_name)
        dim = model.get_sentence_embedding_dimension()
        # Test with sample texts
        texts = [
            'Steve Jobs visited Apple headquarters.',
            'Emmanuel Macron a visité Paris.',
            '\u0645\u063a\u062f \u0645\u0648\u0644\u0629 \u0645\u0639\u0631\u064a\u0629'  # Arabic: "شيخ visits city"
        ]
        embeddings = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        print(f'MODEL: {model_name}')
        print(f'  Dimensions: {dim}')
        print(f'  Batch size: {embeddings.shape}')
        # Print normalized check
        norms = np.linalg.norm(embeddings, axis=1)
        print(f'  Norms: {norms}')
        print()
    except Exception as e:
        print(f'MODEL: {model_name} - ERROR: {str(e)[:100]}')
    finally:
        del model
