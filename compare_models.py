import sys
sys.path.insert(0, r'src')
import numpy as np
from sentence_transformers import SentenceTransformer

model_ids = [
    "sentence-transformers/all-MiniLM-L12-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]

for model_id in model_ids:
    print("=" * 60)
    print(f"MODEL: {model_id}")
    print("=" * 60)
    
    model = SentenceTransformer(model_id, device='cpu')
    dim = model.get_embedding_dimension()
    print(f"Embedding dimension: {dim}")
    
    # Test with Arabic, French, English
    texts = [
        'English text about Apple stock',  # English
        'Texte français sur l\'action Apple',  # French
        '\u0645\u063a\u062f\u064a\u0629 \u0644\u0649 Apple',  # Arabic
    ]
    
    embeddings = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    print(f"Embedding shape: {embeddings.shape}")
    
    norms = [float(np.linalg.norm(emb)) for emb in embeddings]
    print(f"Norms (should be ~1.0): {norms}")
    
    # Compute similarities
    for i, (t, emb) in enumerate(zip(texts, embeddings)):
        print(f"  Text {i+1} ({len(t)} chars): norm={norms[i]:.4f}")
    
    # Similarity between related texts
    sim_eng = float(np.clip(embeddings[0] @ embeddings[1], 0, 1))  # This won't work across languages properly
    # Instead compute individual similarities
    print(f"  English embedding dot with French: {float(np.clip(embeddings[0] @ embeddings[1], 0, 1)):.4f}")
    print(f"  English embedding dot with Arabic: {float(np.clip(embeddings[0] @ embeddings[2], 0, 1)):.4f}")
    print(f"  French embedding dot with Arabic: {float(np.clip(embeddings[1] @ embeddings[2], 0, 1)):.4f}")
    
    # Also test same-language relatedness
    # English: "Apple stock" vs "Apple shares"
    eng_texts = ["Apple stock price rises", "Apple shares go up today"]
    eng_emb = model.encode(eng_texts[:2], normalize_embeddings=True, convert_to_numpy=True)
    eng_sim = float(np.clip(eng_emb[0] @ eng_emb[1], 0, 1))
    print(f"  English related similarity: {eng_sim:.4f}")
    
    # French: "Prix action Apple" vs "Actions Apple montent"
    fr_texts = ["Prix de l'action Apple augmente", "Les actions Apple montent aujourd'hui"]
    fr_emb = model.encode(fr_texts, normalize_embeddings=True, convert_to_numpy=True)
    fr_sim = float(np.clip(fr_emb[0] @ fr_emb[1], 0, 1))
    print(f"  French related similarity: {fr_sim:.4f}")
    
    # Arabic: "سعر سهم أبل" vs "أسهم أبل تزداد"
    arab_texts = ["سعر سهم أبل rises", "أسهم أبل تزداد today"]
    arab_emb = model.encode(arab_texts, normalize_embeddings=True, convert_to_numpy=True)
    arab_sim = float(np.clip(arab_emb[0] @ arab_emb[1], 0, 1))
    print(f"  Arabic related similarity: {arab_sim:.4f}")
    
    del model
    print()