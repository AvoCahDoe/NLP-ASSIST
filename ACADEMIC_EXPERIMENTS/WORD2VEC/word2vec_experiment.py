#!/usr/bin/env python
"""
Word2Vec CBOW vs Skip-Gram Experiment.
Implements both architectures from scratch in PyTorch.
Trains on Arabic news corpus and evaluates embedding quality.
"""

import os
import json
import re
import unicodedata
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# Step 1: Text Extraction and Preprocessing
# ============================================================

ARABIC_NEWS_PATH = r'DATASETS/CLASSIFICATION/Arabic News Classification/0000.parquet'

ARABIC_LETTERS = re.compile(r'[\u0621-\u064A\u064B-\u065F\u0670\u0640]+')

def normalize_arabic_text(text):
    """Normalize Arabic text: NFKC + keep Arabic letters only."""
    text = unicodedata.normalize('NFKC', text)
    # Keep Arabic letters, digits, and spaces only
    filtered = ''.join(char for char in text if char.isalnum() or char.isspace() or char in 'ءأآءؤئ bbى يrl thematic')
    # Simpler: keep only Arabic script range
    Arabic_letters = re.compile(r'[\u0621-\u064A\u064B-\u065F\u0670\u0640]')
    cleaned = ''.join(char for char in text if Arabic_letters.match(char) or char.isdigit() or char.isspace())
    # Normalize whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def extract_texts_from_parquet(path, max_samples=50):
    """Extract text from parquet dataset."""
    extracted = []
    if not os.path.exists(path):
        return extracted
    try:
        df = pd.read_parquet(path)
        print(f'Dataset shape: {df.shape}, columns: {list(df.columns)}')
        # Handle various column names
        text_col = None
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype).startswith('str'):
                text_col = col
                break
        if text_col is None:
            text_col = df.columns[0]
        print(f'Using text column: {text_col}')
        for i in range(min(len(df), max_samples)):
            try:
                val = str(df.iloc[i][text_col])
                if val and val != 'nan' and len(val) > 5:
                    extracted.append(normalize_arabic_text(val))
            except Exception:
                continue
        print(f'Extracted {len(extracted)} texts from parquet')
    except Exception as e:
        print(f'Could not read parquet: {e}')
    return extracted

def build_vocabulary(texts, vocab_size=5000):
    """Build vocabulary from most frequent words."""
    all_tokens = []
    for text in texts:
        tokens = text.split()
        all_tokens.extend([t for t in tokens if t.strip()])
    
    counter = Counter(all_tokens)
    most_common = counter.most_common(vocab_size)
    
    # word -> index mapping
    word_to_idx = {'<UNK>': 0}
    idx_to_word = {0: '<UNK>'}
    for i, (word, _) in enumerate(most_common):
        word_to_idx[word] = i + 1
        idx_to_word[i + 1] = word
    
    print(f'Vocabulary size: {len(word_to_idx)} (including <UNK>)')
    print(f'Types beyond vocabulary (OOV): {len(counter) - vocab_size}')
    
    return word_to_idx, idx_to_word, counter

def text_to_indices(texts, word_to_idx, max_len=None):
    """Convert list of texts to list of token indices."""
    indexed = []
    for text in texts:
        tokens = text.split()
        indices = [word_to_idx.get(t, 0) for t in tokens[:max_len] if t in word_to_idx or t.strip()]
        if indices:
            indexed.append(indices)
    return indexed

def make_context_target_pairs(tokens, window_size=5):
    """
    Generate (context, target) pairs from a list of token indices.
    context: list of surrounding word indices (2*window_size items)
    target: index of the central word
    """
    pairs = []
    for i in range(window_size, len(tokens) - window_size):
        target_idx = tokens[i]
        context_indices = tokens[i-window_size:i] + tokens[i+1:i+window_size+1]
        pairs.append((context_indices, target_idx))
    return pairs

# ============================================================
# Step 2: Model Architectures
# ============================================================

class CBOW(nn.Module):
    """Continuous Bag of Words model with negative sampling."""
    def __init__(self, vocab_size, embed_dim, window_size, neg_samples):
        super(CBOW, self).__init__()
        self.embed_dim = embed_dim
        self.window_size = window_size
        # Embedding layer: context words → hidden vectors
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        # NCE (Noise Contrastive Estimation) loss layer
        self.nce_loss = nn.NCELoss(embed_dim, vocab_size, neg_samples)
        
    def forward(self, input_words, target_words):
        """
        input_words: tensor of shape (batch_size, 2*window_size) — all context word indices
        target_words: tensor of shape (batch_size,) — target word indices
        """
        # Flatten context words
        embeds = self.embeddings(input_words).view(
            input_words.shape[0], 2 * self.window_size, self.embed_dim
        )
        # Average the context embeddings
        embeds = torch.mean(embeds, dim=1)  # (batch_size, embed_dim)
        # NCE loss: compares embedded sentence against target
        loss = self.nce_loss(embeds, target_words)
        return loss

class SkipGram(nn.Module):
    """Skip-Gram model with negative sampling."""
    def __init__(self, vocab_size, embed_dim, window_size, neg_samples):
        super(SkipGram, self).__init__()
        self.embed_dim = embed_dim
        self.window_size = window_size
        # Embedding layer: target word → hidden vector
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        # NCE loss layer
        self.nce_loss = nn.NCELoss(embed_dim, vocab_size, neg_samples)
        
    def forward(self, target_words, input_words):
        """
        target_words: tensor of shape (batch_size,) — target word indices
        input_words: tensor of shape (batch_size, 2*window_size) — context word indices (for NCE)
        """
        # Embed the target word
        embeds = self.embeddings(target_words)  # (batch_size, embed_dim)
        # NCE loss: distinguishes true context from negative samples
        loss = self.nce_loss(embeds, input_words)
        return loss

# ============================================================
# Step 3: Training Loop
# ============================================================

def train_model(model, dataloader, epochs, optimizer, device):
    """Train a Word2Vec model for given epochs."""
    model.train().to(device)
    losses = []
    
    for epoch in range(1, epochs + 1):
        total_loss = 0
        num_batches = 0
        
        for batch in dataloader:
            batch = [t.to(device) for t in batch]
            input_words, target_words = batch
            
            optimizer.zero_grad()
            loss = model(input_words, target_words)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        losses.append(avg_loss)
        print(f'Epoch {epoch}/{epochs} - Average Loss: {avg_loss:.4f}')
    
    return losses

# ============================================================
# Step 4: Evaluation Functions
# ============================================================

def get_nearest_neighbors(model, word_to_idx, idx_to_word, target_word, k=5):
    """Find k nearest neighbors using cosine similarity."""
    if target_word not in word_to_idx:
        return [(target_word, 'Not in vocabulary')]
    
    target_idx = word_to_idx[target_word]
    target_emb = model.embeddings.weight.data[target_idx].unsqueeze(0)  # (1, embed_dim)
    
    # Compute cosine similarity with all words
    embeddings = model.embeddings.weight.data  # (vocab_size, embed_dim)
    dot = torch.mm(target_emb, embeddings.t())  # (1, vocab_size)
    
    # Normalize for cosine similarity
    target_norm = torch.norm(target_emb).item()
    all_norms = torch.norm(embeddings, dim=1).item()
    cosine_sim = dot.squeeze() / (target_norm * all_norms + 1e-8)
    
    # Get top-k+1 (excluding the target word itself)
    topk_val, topk_idx = torch.topk(cosine_sim, k=k+1)
    
    neighbors = []
    for val, idx in zip(topk_val.tolist(), topk_idx.tolist()):
        if idx == target_idx:
            continue  # skip the target word itself
        word = idx_to_word.get(idx, '<UNK>')
        neighbors.append((word, val))
    
    return neighbors[:k]

def compute_cosine_similarity(model, word_to_idx, idx_to_word, word_pairs):
    """Compute cosine similarity for given word pairs."""
    results = []
    for w1, w2 in word_pairs:
        if w1 not in word_to_idx or w2 not in word_to_idx:
            results.append((w1, w2, 'OOV'))
            continue
        idx1 = word_to_idx[w1]
        idx2 = word_to_idx[w2]
        v1 = model.embeddings.weight.data[idx1]
        v2 = model.embeddings.weight.data[idx2]
        sim = torch.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
        results.append((w1, w2, sim))
    return results

# ============================================================
# Main Execution
# ============================================================

def main():
    print('=' * 60)
    print('WORD2VEX CBOW vs Skip-Gram Experiment')
    print('=' * 60)
    
    # Step 1: Extract texts
    print('\n[1] Extracting texts from dataset...')
    texts = extract_texts_from_parquet(ARABIC_NEWS_PATH, max_samples=50)
    
    # Fallback if no dataset
    if not texts:
        print('Using fallback synthetic Arabic corpus...')
        texts = [
            'جامعة الملك سعود تُجرى بحوثاً في الذكاء الاصطناعي',
            'التقنيات الحديثة تطور البرمجيات بسرعة',
            'معالجة اللغة الطبيعية مجالات واسعة',
            'نموذج التعلم العميق يحقق نتائج ممتازة',
            'البحث العلمي يتطلب بيانات كافية',
            'الذكاء الاصطناعي مستقبل التعليم',
            'التعلم العميق الشبكات العصبية',
            'اللغة العربية معالجة متنوعة',
        ]
        print(f'Using fallback corpus: {len(texts)} texts')
    
    # Step 2: Build vocabulary
    print('\n[2] Building vocabulary...')
    word_to_idx, idx_to_word, counter = build_vocabulary(texts, vocab_size=5000)
    
    # Step 3: Create context-target pairs
    print('\n[3] Generating context-target pairs...')
    all_pairs = []
    for text in texts:
        tokens = text_to_indices([text], word_to_idx)[0]  # get indices for one text
        if len(tokens) > 10:  # need minimum length for window
            pairs = make_context_target_pairs(tokens, window_size=5)
            all_pairs.extend(pairs)
    
    print(f'Total context-target pairs: {len(all_pairs)}')
    
    if len(all_pairs) == 0:
        print('No pairs generated; falling back to synthetic data generation.')
        # Generate synthetic simple pairs for demonstration
        vocab_list = list(word_to_idx.keys())
        all_pairs = []
        for _ in range(100):
            target = random.randrange(1, len(word_to_idx))
            context = [random.randrange(1, len(word_to_idx)) for _ in range(10)]
            all_pairs.append((context, target))
        print(f'Generated {len(all_pairs)} synthetic pairs.')
    
    # Step 4: Create DataLoader
    print('\n[4] Creating DataLoader...')
    
    class PairDataset(torch.utils.data.Dataset):
        def __init__(self, pairs, vocab_size, window_size):
            self.pairs = pairs
            self.vocab_size = vocab_size
            self.window_size = window_size
            
        def __len__(self):
            return len(self.pairs)
        
        def __getitem__(self, idx):
            context_indices, target_idx = self.pairs[idx]
            # Convert to tensors
            context_tensor = torch.tensor(context_indices, dtype=torch.long)
            target_tensor = torch.tensor(target_idx, dtype=torch.long)
            return context_tensor, target_tensor
    
    dataset = PairDataset(all_pairs, vocab_size=len(word_to_idx), window_size=5)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)
    
    # Step 5: Initialize models
    print('\n[5] Initializing models...')
    vocab_size = len(word_to_idx)
    embed_dim = 300
    window_size = 5
    neg_samples = 5
    
    cbow_model = CBOW(vocab_size, embed_dim, window_size, neg_samples).to(device)
    skipgram_model = SkipGram(vocab_size, embed_dim, window_size, neg_samples).to(device)
    
    # Step 6: Optimizers
    cbow_optimizer = optim.Adam(cbow_model.parameters(), lr=0.001)
    skipgram_optimizer = optim.Adam(skipgram_model.parameters(), lr=0.001)
    
    # Step 7: Train models
    print('\n[6] Training CBOW model...')
    cbow_losses = train_model(cbow_model, dataloader, epochs=10, optimizer=cbow_optimizer, device=device)
    
    print('\n[7] Training Skip-Gram model...')
    skipgram_losses = train_model(skipgram_model, dataloader, epochs=10, optimizer=skipgram_optimizer, device=device)
    
    # Step 8: Evaluation
    print('\n[8] Evaluating models...')
    
    # Get nearest neighbors for some sample words
    sample_words = ['كبير', 'جامعة', 'بحث', 'خير', 'وقت']
    
    print('\n=== CBOW Nearest Neighbors ===')
    for word in sample_words:
        neighbors = get_nearest_neighbors(cbow_model, word_to_idx, idx_to_word, word, k=3)
        print(f'  {word}: {[n[0] for n in neighbors]}')
    
    print('\n=== Skip-Gram Nearest Neighbors ===')
    for word in sample_words:
        neighbors = get_nearest_neighbors(skipgram_model, word_to_idx, idx_to_word, word, k=3)
        print(f'  {word}: {[n[0] for n in neighbors]}')
    
    # Compute cosine similarities
    word_pairs = [
        ('كبير', 'صغير'),
        ('جامعة', 'كلية'),
        ('بحث', 'دراسة'),
        ('حديث', 'قديم'),
    ]
    
    print('\n=== Cosine Similarities ===')
    cbow_sims = compute_cosine_similarity(cbow_model, word_to_idx, idx_to_word, word_pairs)
    skipgram_sims = compute_cosine_similarity(skipgram_model, word_to_idx, idx_to_word, word_pairs)
    
    for (w1, w2), c1, c2 in zip(word_pairs, cbow_sims, skipgram_sims):
        print(f'  {w1} - {w2}: CBOW={c1[2]:.4f}, Skip-Gram={c2[2]:.4f}')
    
    # Step 9: Save models
    print('\n[9] Saving models...')
    os.makedirs('models', exist_ok=True)
    
    torch.save({
        'model_state_dict': cbow_model.state_dict(),
        'vocab_size': vocab_size,
        'embed_dim': embed_dim,
        'word_to_idx': word_to_idx,
        'idx_to_word': idx_to_word,
        'model_type': 'CBOW',
    }, 'models/cbow_model.pt')
    
    torch.save({
        'model_state_dict': skipgram_model.state_dict(),
        'vocab_size': vocab_size,
        'embed_dim': embed_dim,
        'word_to_idx': word_to_idx,
        'idx_to_word': idx_to_word,
        'model_type': 'Skip-Gram',
    }, 'models/skipgram_model.pt')
    
    print('Models saved to models/ directory.')
    
    # Step 10: Plot loss curves (if matplotlib available)
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, 11), cbow_losses, label='CBOW', marker='o')
        plt.plot(range(1, 11), skipgram_losses, label='Skip-Gram', marker='s')
        plt.title('Training Loss Curves: CBOW vs Skip-Gram')
        plt.xlabel('Epoch')
        plt.ylabel('Average Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        os.makedirs('results', exist_ok=True)
        plt.savefig('results/loss_curve.png', dpi=150, bbox_inches='tight')
        print('Loss curve saved to results/loss_curve.png')
        plt.show()
    except Exception as e:
        print(f'Could not save loss curve: {e}')
    
    print('\n' + '=' * 60)
    print('Experiment complete!')
    print('=' * 60)
    
    # Print final summary
    print('\n--- Final Summary ---')
    print(f'CBOW final loss: {cbow_losses[-1]:.4f}')
    print(f'Skip-Gram final loss: {skipgram_losses[-1]:.4f}')
    print(f'CBOW is faster to converge: {cbow_losses[-1] < skipgram_losses[-1]}')
    print(f'Device used: {device}')

if __name__ == '__main__':
    main()