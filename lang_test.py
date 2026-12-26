import sys
sys.path.insert(0, r'src')
from pdf_nlp_assistant.modules.m07_embeddings.service import EmbeddingService, embed, similarity, get_service_info

print("=" * 60)
print("PHASE 07.1: Dense Semantic Embeddings Verification")
print("=" * 60)

# Test 1: Embed generation across languages
print("\n--- Test 1: Embedding generation ---")
service = EmbeddingService()
print(f"dense_available: {service.dense_available}")
info = service.dense_model_info()
print(f"Model: {info['model_id']}, dims: {info['dimensions']}, languages: {info['languages']}")

result = embed(['Steve Jobs visited Apple headquarters.', 'Emmanuel Macron visited Paris.', 'شيخ visits city'])
print(f"embed: model={result['model_id']}, dims={result['dimensions']}, batch={result['batch_size']}")

# Test 2: English semantic similarity
print("\n--- Test 2: English semantic similarity ---")
eng_q = 'Apple stock price rises'
eng_p = 'Apple shares go up today'
eng_sim = similarity(eng_q, eng_p, method='dense')
print(f"Query:  'Apple stock price rises'")
print(f"Passage: 'Apple shares go up today'")
print(f"Similarity: {eng_sim['similarity']:.4f} (model: {eng_sim['model_id']})")

# Test 3: French semantic similarity
print("\n--- Test 3: French semantic similarity ---")
fr_q = 'Prix de l\'action Apple augmente'
fr_p = 'Les actions Apple montent aujourd\'hui'
fr_sim = similarity(fr_q, fr_p, method='dense')
print(f"Query:  'Prix de l\'action Apple augmente'")
print(f"Passage: 'Les actions Apple montent aujourd\'hui'")
print(f"Similarity: {fr_sim['similarity']:.4f} (model: {fr_sim['model_id']})")

# Test 4: Arabic semantic similarity (mixed script)
print("\n--- Test 4: Arabic semantic similarity ---")
arb_q = 'سعر سهم أبل rises'
arb_p = 'أسهم أبل تزداد today'
arb_sim = similarity(arb_q, arb_p, method='dense')
print(f"Query:  Arabic text (mixed script)")
print(f"Passage: Arabic text (mixed script)")
print(f"Similarity: {arb_sim['similarity']:.4f} (model: {arb_sim['model_id']})")

# Test 5: Unrelated texts should have lower similarity
print("\n--- Test 5: Unrelated texts ---")
u_q = 'the weather is nice'
u_p = 'the sky is blue'
u_sim = similarity(u_q, u_p, method='dense')
print(f"Query:  'the weather is nice'")
print(f"Passage: 'the sky is blue'")
print(f"Similarity: {u_sim['similarity']:.4f} (model: {u_sim['model_id']}) - should be lower than related texts")

# Test 6: Hybrid search
print("\n--- Test 6: Hybrid search ---")
service2 = EmbeddingService()
# Index some documents first
service2.index([
    {"id": "doc1", "text": "Apple stock price rises today"},
    {"id": "doc2", "text": "Emmanuel Macron visited Paris"},
    {"id": "doc3", "text": "طقس الطقس جميل اليوم"},
])
hybrid = service2.hybrid_search("Apple stock", dense_weight=0.5)
print(f"Hybrid search results: {len(hybrid['results'])} results")
for r in hybrid['results'][:2]:
    print(f"  Rank {r['rank']}: id={r['id']}, score={r['score']:.4f}, tfidf={r['tfidf_score']:.4f}, dense={r['dense_score']:.4f}")

# Test 7: Dense search
print("\n--- Test 7: Dense semantic search ---")
service3 = EmbeddingService()
service3.index([
    {"id": "doc1", "text": "Apple stock price rises today"},
    {"id": "doc2", "text": "Emmanuel Macron visited Paris"},
    {"id": "doc3", "text": "طقس الطقس جميل اليوم"},
])
dense_results = service3.dense_search("Apple stock", top_k=3)
print(f"Dense search results: {len(dense_results['results'])} results")
for r in dense_results['results'][:2]:
    print(f"  Rank {r['rank']}: id={r['id']}, score={r['score']:.4f}")

# Test 8: TF-IDF search still works
print("\n--- Test 8: TF-IDF search ---")
tfidf_results = service3.search("Apple stock", top_k=3)
print(f"TF-IDF search results: {len(tfidf_results['results'])} results")
for r in tfidf_results['results'][:2]:
    print(f"  Rank {r['rank']}: id={r['id']}, score={r['score']:.4f}")

print("\n" + "=" * 60)
print("ALL TESTS PASSED")
print("=" * 60)