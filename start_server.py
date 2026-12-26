import subprocess, sys, os, time, signal

cwd = r'C:\Users\USER\Desktop\PDF_NLP_ASSISTANT'
proc = subprocess.Popen(
    [sys.executable, '-m', 'uvicorn', 'pdf_nlp_assistant.api.app:app', '--host', '127.0.0.1', '--port', '8000'],
    cwd=cwd,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
print(f"Started server PID {proc.pid}")
time.sleep(3)

# Test health endpoint
import httpx
try:
    r = httpx.get('http://127.0.0.1:8000/health', timeout=5)
    print(f"Health: {r.status_code} - {r.json()}")
except Exception as e:
    print(f"Health error: {e}")

# Test models endpoint
try:
    r = httpx.get('http://127.0.0.1:8000/api/word2vec/models', timeout=5)
    print(f"Word2vec models: {r.status_code}")
    if r.status_code == 200:
        print(f"  Response: {r.text[:200]}")
    else:
        print(f"  Error: {r.text}")
except Exception as e:
    print(f"Word2vec models error: {e}")

# Test embeddings models endpoint
try:
    r = httpx.get('http://127.0.0.1:8000/api/embeddings/models', timeout=5)
    print(f"Embeddings models: {r.status_code}")
    if r.status_code == 200:
        print(f"  Response: {r.text[:200]}")
    else:
        print(f"  Error: {r.text}")
except Exception as e:
    print(f"Embeddings models error: {e}")

# Test sentiment models endpoint
try:
    r = httpx.get('http://127.0.0.1:8000/api/sentiment/models', timeout=5)
    print(f"Sentiment models: {r.status_code}")
    if r.status_code == 200:
        print(f"  Response: {r.text[:200]}")
    else:
        print(f"  Error: {r.text}")
except Exception as e:
    print(f"Sentiment models error: {e}")

print("\nServer test complete. Keeping server running...")
# Don't kill the server - let it keep running