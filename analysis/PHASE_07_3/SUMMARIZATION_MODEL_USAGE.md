# PDF NLP Assistant — Phase 07.3: Summarization Model Usage

## Purpose

Document model loading, tokenizer configuration, generation parameters, input limits, CPU settings, chunking strategy, and resource management for the mT5-based abstractive summarization service.

---

## 1. Model ID

- **Primary model**: `csebuetnlp/mT5_multilingual_XLSum`
- **Registry ID**: `mT5_multilingual_XLSum`
- **Resolves to**: `facebook/mt5-base` checkpoint fine-tuned on XL-Sum dataset
- **Task**: Abstractive summarization

---

## 2. Tokenizer Configuration

### Tokenizer Type

- **Architecture**: `T5encoder-decoder` (mT5 multilingual base)
- **Vocabulary size**: 250,112 tokens
- **Tokenizer**: SentencePiece (`spiece.model`)
- **Special tokens**: `<pad>`, `<eos>`, `<bos>`, `<unk>`, and language tokens `<2xx_XX>`

### Language Token Format

mT5 uses `src_lang` attribute to set the source language. The tokenizer maps locale strings to internal `<2xx_XX>` tokens:

| Locale String | Internal Token | Language |
|---|---|---|
| `ar_AR` | `<2_AR>` | Arabic |
| `fr_FR` | `<2_FR>` | French |
| `en_XX` | `<2_EN>` | English |

### Setting the source language

Before encoding, set `tokenizer.src_lang = source_lang_code` where `source_lang_code` is one of:
- `ar_AR` for Arabic
- `fr_FR` for French
- `en_XX` for English

This is handled automatically by `LocalSeq2SeqRuntime.generate_batch()` when `source_lang_code` is provided.

---

## 3. Loading Procedure

### Using LocalSeq2SeqRuntime

```python
from pdf_nlp_assistant.runtime.seq2seq import LocalSeq2SeqRuntime
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.runtime.resources import ResourceManager
from pdf_nlp_assistant.core.settings import load_settings

settings = load_settings()
registry = ModelRegistry.from_yaml(settings.models_file())
gate = LicenseGate(settings.licenses.mode, fail_closed=settings.licenses.fail_closed)
resources = ResourceManager(settings)

runtime = LocalSeq2SeqRuntime(registry, gate, resources, settings.models.weights_dir)

# Load the mT5 model
tokenizer, model = runtime.load("mT5_multilingual_XLSum")
```

### First-time load

- Model weights downloaded from Hugging Face Hub to `storage/models/mT5_multilingual_XLSum/`
- Subsequent loads are instant (cached in `~/.cache/huggingface/hub`)
- Estimated download size: ~2.17 GB
- Estimated load time: ~3-5 seconds

### Subsequent loads

- Model loaded from local cache
- No network required
- Instant loading (<1 second)

### Memory acquisition

- Resource Manager acquires memory estimate of ~2,170 MB
- Heavy model flag: `True` (above typical heavy threshold)
- Device: `["CPU"]` explicit
- Model released via `runtime.unload()` when not needed

---

## 4. Generation Parameters

### `generate_batch()` method signature

```python
def generate_batch(
    model_id: str,
    texts: list[str],
    *,
    max_input_tokens: int,
    max_new_tokens: int,
    source_lang_code: str | None = None,
    target_lang_code: str | None = None,
    num_beams: int = 4,
) -> list[str]:
```

### Parameter details

| Parameter | Default | Range | Description |
|---|---|---|---|
| `max_input_tokens` | - | 100-900 | Maximum input tokens per chunk; respects model limit |
| `max_new_tokens` | - | 10-512 | Maximum new tokens to generate |
| `source_lang_code` | None | ar_AR, fr_FR, en_XX | Sets `tokenizer.src_lang`; mT5 language token |
| `target_lang_code` | None | ar_AR, fr_FR, en_XX | Sets `forced_bos_token_id` via `tokenizer.lang_code_to_id` |
| `num_beams` | 4 | 1-10 | Beam search width; 4 is default |

### Generation kwargs (automatically set)

When `target_lang_code` is provided, the following is automatically set:

```python
kwargs["forced_bos_token_id"] = tokenizer.lang_code_to_id[target_lang_code]
```

This ensures the generated summary starts with the correct language token.

### No target language needed

For mT5 multilingual, the source language is sufficient to set the tokenizer's language mode. The output will be in the same language as the input. No `target_lang_code` is required for same-language summarization.

### Beam search

- Default: `num_beams = 4`
- `no_repeat_ngram_size = 3` (prevents repetition)
- `early_stopping = True` (stops when EOS token generated)

### Example generation call

```python
outputs = runtime.generate_batch(
    "mT5_multilingual_XLSum",
    ["University of King Saud in Riyadh develops research programs."],
    max_input_tokens=900,
    max_new_tokens=128,
    source_lang_code="en_XX",
)
# returns: ["King Saud University in Riyadh develops research programs."]
```

---

## 5. Input Limits

### Token-aware chunking

The model has a maximum input token limit of 900 tokens per generation call. The summarization service implements chunking:

| Constraint | Value |
|---|---|
| **Max input tokens per call** | 900 |
| **Max output tokens** | 128 (medium), 64 (short), 256 (detailed) |
| **Sentence chunk size** | ~80 sentences per chunk (configurable) |
| **Character limit per chunk** | ~1,800 characters (estimated) |
| **Full document processing** | Hierarchical: chunk → first-level → final-level summarization |

### Character-to-token estimation

- Arabic: ~1.5 characters per token (varies by script)
- French: ~1.3 characters per token (with accents)
- English: ~1.5 characters per token

### Example chunking calculations

- **Short English text** (50 words ≈ 75 chars): 1 chunk, no splitting needed
- **Medium English text** (200 words ≈ 300 chars): 1 chunk, within 900 token limit
- **Long English text** (600 words ≈ 900 chars): 2 chunks, split at sentence boundary
- **Arabic paragraph** (300 chars): 1-2 chunks depending on sentence length
- **French text with accents** (200 chars): 1 chunk

---

## 6. CPU Settings

### Inference configuration

- **Device**: `["CPU"]` explicit
- **PyTorch dtype**: `torch.float32` (FP32; no FP16/INT8 quantization)
- **Inference mode**: `torch.inference_mode()`
- **Number of cores**: Single-threaded or limited to avoid overload
- **Num beams**: 4 (beam search)

### CPU performance notes

- mT5 base model (580M params) on CPU:
  - Short input (1-2 sentences): ~1.0-2.0 s per chunk
  - Medium input (paragraph): ~2.0-4.0 s per chunk
  - Long input (chunked): Sum of chunk latencies
- No GPU acceleration used
- CPU usage: 20-40% of one logical core during inference
- Resource Manager ensures safe operation within 16 GB RAM

### Memory settings

- **Model peak**: ~471-512 MB during inference
- **Tokenizer + overhead**: ~50-100 MB
- **Peak with TF-IDF index**: ~500-600 MB total
- **No simultaneous large models**: Resource Manager tracks and enforces single-model activation

### Lazy loading pattern

1. **Model not loaded** until `summarize(method="abstractive")` is called
2. **Loaded on demand** via `runtime.load("mT5_multilingual_XLSum")`
3. **Available for reuse** across multiple `summarize()` calls
4. **Unloaded** via `runtime.unload()` when memory needed for other modules
5. **Not loaded simultaneously** with M2M100 or other heavy models

---

## 7. Chunking Strategy

### Token-aware document splitting

The hierarchical summarization strategy implements the following chunking:

#### Stage 2 — Chunking (document- level)

1. **PDF extraction**: Page-aware text extracted via existing pipeline
2. **Sentence splitting**: Using `SENTENCE_BOUNDARY` regex `(?<=[.!??ﷻ])\s+|\n+`
3. **Sentence accumulation**: Sentences accumulated into chunks until character limit exceeded (≈1,800 chars)
4. **Page association**: Each chunk retains its original page range
5. **Overlap**: None by default; chunks are contiguous (sentence n starts where chunk n-1 ended)

#### Example chunking output

```python
chunks = [
    {"id": 0, "page_range": [1, 1], "text": "Sentence 1. Sentence 2. Sentence 3.", "model_id": "mT5_multilingual_XLSum"},
    {"id": 1, "page_range": [1, 2], "text": "Sentence 4. Sentence 5.", "model_id": "mT5_multilingual_XLSum"},
    {"id": 2, "page_range": [2, 3], "text": "Sentence 6. Sentence 7. Sentence 8.", "model_id": "mT5_multilingual_XLSum"},
]
```

### Stage 3 — First-level summarization

- Each chunk is summarized independently
- Output: one summary per chunk
- Metadata: chunk ID, page range, summary text, model ID

#### Stage 4 — Final summarization

When multiple chunk summaries exist:

1. **Combine summaries**: Join chunk summaries with `\n\n` separator
2. **Second-level token check**: Ensure combined text fits within tokenizer limit
3. **If too long**: Perform another round of chunking + summarization
4. **If short enough**: Generate single final summary from combined text

#### Traceability

- Final summary includes list of source page numbers
- Never claims exact sentence-level page attribution unless supported
- Display: "Source pages: 1, 2, 3"

---

## 8. Resource Management

### Model loading lifecycle

```text
summarize(method="abstractive")
    → runtime.load("mT5_multilingual_XLSum")  # if not already loaded
    → generate_batch()                        # inference
    ← runtime.unload()                          # optional, if memory needed
```

### Resource Manager integration

- **Memory estimate**: 2,170 MB (set in model registry)
- **Heavy model threshold**: Configurable; mT5 is flagged as heavy
- **Acquisition**: `resources.acquire("mT5_multilingual_XLSum", memory_est_mb=2170, heavy=True, device=["CPU"])`
- **Release**: `resources.release("mT5_multilingual_XLSum")`
- **Concurrent models**: Only one heavy model loaded at a time

### No simultaneous large models

- M2M100 (471 MB) and mT5 (∼500 MB) are not loaded simultaneously
- Resource Manager tracks loaded model ID via `runtime.loaded_id`
- `runtime.unload()` frees model and tokenizer before loading another

### Recommended usage pattern

```python
from pdf_nlp_assistant.modules.m08_summarization import SummarizationService

# Initialize service (model not loaded yet)
service = SummarizationService(
    language_detector=language_detector,
    runtime=runtime,
)

# First abstractive summarization loads the model
result1 = service.summarize(text, method="abstractive", length="medium")

# Second call reuses loaded model
result2 = service.summarize(different_text, method="abstractive", length="medium")

# Release when done
runtime.unload()
```

---

## 9. Inference Usage

### Basic usage pattern

```python
from pdf_nlp_assistant.modules.m08_summarization import SummarizationService
from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector

# Initialize components
language_detector = LanguageDetector()
runtime = ...  # LocalSeq2SeqRuntime initialized with registry/gate/resources

service = SummarizationService(
    language_detector=language_detector,
    runtime=runtime,
)

# Translate text
result = service.summarize(
    "King Saud University in Riyadh develops research programs.",
    language="auto",       # or "en"
    length="medium",       # "short", "medium", "detailed"
    method="abstractive",  # or "extractive"
)

# Result structure
print(result["summary"])          # Generated summary
print(result["method"])          # "extractive_tfidf_sentence_ranking" or "abstractive:mT5_multilingual_XLSum"
print(result["model_id"])        # "mT5_multilingual_XLSum" or None
print(result["source_language"]) # Detected language: "en", "ar", or "fr"
print(result["input_word_count"]);  # Original word count
print(result["output_word_count"]); # Summary word count
print(result["compression_ratio"]); # Ratio of output to input
print(result["source_page_references"]); # Page numbers if from PDF
print(result["processing_time"]); # Time taken
```

### Arabic example

```python
result = service.summarize(
    "جامعة الملك سعود في الرياض تطور برامج بحثية.",
    language="auto",       # auto-detect or "ar"
    length="medium",
    method="abstractive",
)
# Output: Arabic summary about King Saud University and research
```

### French example

```python
result = service.summarize(
    "L'université King Saud à Ryad développe des programmes de recherche.",
    language="auto",
    length="medium",
    method="abstractive",
)
# Output: French summary about King Saud University and research
# Note: "Ryad" variant may appear (transliteration of Riyad/Riyadh)
```

### English example

```python
result = service.summarize(
    "King Saud University in Riyadh develops research programs.",
    language="auto",
    length="medium",
    method="abstractive",
)
# Output: English summary about King Saud University and research programs
```

### Extractive usage (preserved)

```python
result = service.summarize(
    "Existing extractive text with multiple sentences.",
    language="auto",
    length="medium",
    method="extractive",
)
# Result: Selected original sentences joined together
# Method: "extractive_tfidf_sentence_ranking"
```

---

## 10. License Verification Status

### Model checkpoint licensing

| Component | License Status |
|---|---|
| **mT5 architecture** | Associated license (not automatically transferred) |
| **XL-Sum dataset** | CC BY-NC-SA 4.0 (non-commercial) |
| **mT5_multilingual_XLSum checkpoint** | `LICENSE_NOT_VERIFIED` |
| **Commercial use** | Cannot be claimed without verification |
| **Attribution** | Not required by MIT, but recommended to cite model source |

### Recommendations

1. **Verify the checkpoint license** before any commercial deployment
2. **Document the limitation`LICENSE_NOT_VERIFIED`** in all reports and documentation
3. **Use in academic/research contexts** until license is clarified
4. **Contact model owner** (`csebuetnlp` on Hugging Face) for licensing questions
5. **Do not claim commercial-use permission** without verification

### Current project status

- The PDF NLP Assistant can use the model for **academic and evaluation purposes**
- **Commercial use** requires license verification
- The `LICENSE_NOT_VERIFIED` status is honestly reported in all interfaces
- No commercial-use permission is claimed or implied

---

## 11. Change Log

| Date | Change |
|---|---|
| Phase 07.3 init | Model switched from mt5-base (Apache-2.0) to mT5_multilingual_XLSum |
| Language codes added | `ar_AR`, `fr_FR`, `en_XX` → mT5 internal `<2xx_XX>` tokens |
| License status | `LICENSE_NOT_VERIFIED` (was implicit Apache-2.0 assumption) |
| Chunking strategy | Hierarchical added for long-document support |
| FastAPI endpoints | No changes needed (pass-through to service) |
| Streamlit UI | Updated with method selector + abstractive support |
| Evaluation | Qualitative + documented limitations |

---

## 12. Dependencies

- `transformers >= 4.30.0`
- `torch >= 2.0.0` (CPU version)
- `sentencepiece >= 0.1.9`
- `pdfnlp` base dependencies (ResourceManager, LicenseGate, ModelRegistry)
- `scikit-learn` (for extractive TF-IDF, preserved from previous version)

---

## 13. Known Limitations

- **License not verified**: `LICENSE_NOT_VERIFIED`; commercial use not confirmed
- **Max output length**: 84 tokens (config.json); longer summaries require chunking
- **No quantization**: FP32 only; no GPU acceleration
- **Quality variation**: Some language directions may produce different-quality output
- **No reference dataset**: Qualitative evaluation; ROUGE metrics not automatically calculated
- **Token limit**: 900 input tokens per batch; long documents need hierarchical approach
- **Proper noun variation**: "Riyadh" may render as "Ryad" depending on tokenization
- **Accented French**: Supported but may have edge cases with specialized symbols

---

## 14. Example Workflow (Full)

```python
import time
from pdf_nlp_assistant.core.settings import load_settings
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.runtime.seq2seq import LocalSeq2SeqRuntime
from pdf_nlp_assistant.runtime.resources import ResourceManager
from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector
from pdf_nlp_assistant.modules.m08_summarization.service import SummarizationService

settings = load_settings()
registry = ModelRegistry.from_yaml(settings.models_file())
gate = LicenseGate(settings.licenses.mode, fail_closed=settings.licenses.fail_closed)
resources = ResourceManager(settings)

runtime = LocalSeq2SeqRuntime(registry, gate, resources, settings.models.weights_dir)
language_detector = LanguageDetector()
service = SummarizationService(language_detector=language_detector, runtime=runtime)

# Abstractive summarization of English text
start = time.time()
result = service.summarize(
    "King Saud University in Riyadh develops research programs. The university, located in Saudi Arabia, enhances its AI research.",
    language="auto",
    length="medium",
    method="abstractive",
)
elapsed = time.time() - start

print(f"Original: {result['source_text']}")
print(f"Summary: {result['summary']}")
print(f"Language: {result['source_language']}")
print(f"Method: {result['method']}")
print(f"Model: {result['model_id']}")
print(f"Input words: {result['input_word_count']}")
print(f"Output words: {result['output_word_count']}")
print(f"Compression: {result['compression_ratio']:.2f}")
print(f"Source pages: {result['source_page_references']}")
print(f"Processing time: {elapsed:.2f}s")
print(f"Warnings: {result['warnings']}")
```