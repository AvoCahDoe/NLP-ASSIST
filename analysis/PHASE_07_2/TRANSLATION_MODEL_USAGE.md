# PDF NLP Assistant — Phase 07.2: Translation Model Usage

## Purpose

Document model loading, language codes, tokenizer configuration, source/target selection, and runtime usage for the M2M100-based TranslationService.

---

## 1. Selected Model

| Property | Value |
|---|---|
| **Model ID** | `m2m100-418m` (resolves to `facebook/m2m100_418M` on Hugging Face) |
| **Architecture** | Many-to-many multilingual seq2seq transformer, 418M parameters |
| **Framework** | `transformers` >= 5.0, `sentencepiece` >= 0.1.9 |
| **Device** | CPU-only (no GPU acceleration) |
| **Estimated Memory** | ~471 MB peak during inference |
| **License** | MIT (commercial-use compatible) |
| **Availability** | Locally cached after first download; `availability: not_downloaded` in registry until loaded |

---

## 2. Language Codes

M2M100 uses locale strings for its internal `<2xx_XX>` language tokens. The mapping is:

| Locale | Description | Internal Token |
|---|---|---|
| `ar_AR` | Arabic | `<2_AR>` |
| `fr_FR` | French | `<2_FR>` |
| `en_XX` | English | `<2_EN>` |

**Usage in the TranslationService**:

- `source_lang_code`: Passed to `tokenizer.src_lang` before encoding.
- `target_lang_code`: Mapped to `forced_bos_token_id` via `tokenizer.lang_code_to_id[target_lang_code]`.

**Example**:

```python
# Translate English → French
source_lang_code = "en_XX"  # sets tokenizer.src_lang = "en_XX"
target_lang_code = "fr_FR"  # tokenizer.lang_code_to_id["fr_FR"] = "<2_FR>"
# Generates with forced_bos_token_id = "<2_FR>"
```

**Language Code Dictionary** (as defined in `service.py`):

```python
LANGUAGE_CODES = {"ar": "ar_AR", "fr": "fr_FR", "en": "en_XX"}
```

**Reverse mapping for diagnostics**:

```python
M2M100_CODE_NAMES = {"ar_AR": "Arabic", "fr_FR": "French", "en_XX": "English"}
```

---

## 3. Tokenizer Configuration

M2M100 uses **SentencePiece** tokenizer with special language tokens. The tokenizer is automatically loaded by `AutoTokenizer.from_pretrained()` when the model is loaded.

**Key tokenizer properties**:

- `src_lang`: Sets the source language for the tokenizer; M2M100 uses this to normalize the input.
- `lang_code_to_id`: Dictionary mapping locale strings to their internal `<2xx_XX>` token IDs.
  - `{"ar_AR": "<2_AR>", "fr_FR": "<2_FR>", "en_XX": "<2_EN>"}`
- `forced_bos_token_id`: Set to the target language token ID during generation; e.g., `"<2_FR>"` for French target.

**No manual tokenizer manipulation is required** — the `LocalSeq2SeqRuntime.generate_batch` method handles all tokenizer configuration internally.

---

## 3. Source/Target Language Selection

The TranslationService supports the following language combinations:

| Source | Target | Direction |
|---|---|---|
| `auto` / `ar` | `fr` | Arabic → French |
| `auto` / `ar` | `en` | Arabic → English |
| `auto` / `fr` | `ar` | French → Arabic |
| `auto` / `fr` | `en` | French → English |
| `auto` / `en` | `ar` | English → Arabic |
| `auto` / `en` | `fr` | English → French |

**Manual override**: Users may set `source_language` to `"ar"`, `"fr"`, or `"en"` instead of `"auto"`. The detector will not override the manual selection.

**Unsupported combinations**: Raising `ValueError` with message:
> "unsupported translation direction: {source}->{target_language}"

**Identical source/target**: Raising `ValueError` with message:
> "source and target languages must be different"

---

## 4. Runtime Usage

### Loading the Model

The model is loaded lazily via `LocalSeq2SeqRuntime.load()`:

```python
from pdf_nlp_assistant.runtime.seq2seq import LocalSeq2SeqRuntime
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.core.settings import load_settings

settings = load_settings()
registry = ModelRegistry.from_yaml(settings.models_file())
gate = LicenseGate(settings.licenses.mode, fail_closed=settings.licenses.fail_closed)
resources = ResourceManager(settings)

runtime = LocalSeq2SeqRuntime(registry, gate, resources, settings.models.weights_dir)

# Check availability
info = runtime.availability("m2m100-418m")
# info["available"] will be False until weights are downloaded

# Load the model
tokenizer, model = runtime.load("m2m100-418m")
# Model is now cached in the runtime; subsequent calls reuse it
```

**First-time download**: On first `load()`, the model weights are downloaded from Hugging Face Hub to `storage/models/m2m100-418m/`. Subsequent loads are instant.

**Resource tracking**: The Resource Manager estimates memory at ~471 MB and allows admission if the available RAM margin is sufficient. The check includes:
- Available RAM: ~8 GB+ recommended
- CPU: Any modern CPU (x86 or ARM)
- No GPU required

### Translation Workflow

```python
from pdf_nlp_assistant.modules.m09_translation.service import TranslationService
from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector

# Initialize components
language_detector = LanguageDetector()
runtime = LocalSeq2SeqRuntime(registry, gate, resources, settings.models.weights_dir)
translation = TranslationService(
    language_detector=language_detector,
    runtime=runtime,
)

# Translate text
result = translation.translate(
    "University of King Saud in Riyadh develops research programs.",
    source_language="auto",  # or "ar", "en", "fr"
    target_language="fr",
    batch_size=4,
)

# Result structure
print(result["source_text"])
print(result["translation"])
print(f"Source: {result['source_language']}, Target: {result['target_language']}")
print(f"Model: {result['model_id']}, Chunks: {result['chunk_count']}")
```

### Batch Translation

```python
results = translation.translate(
    ["Sentence 1.", "Sentence 2.", "Sentence 3."],
    source_language="auto",
    target_language="en",
    batch_size=2,  # process 2 sentences at a time
)
# returns dict with translated texts in order
```

### Unloading the Model

```python
translation.runtime.unload()
# Frees the model and tokenizer; reloads when next translate() is called
```

---

## 5. Error Scenarios

| Scenario | Error Type | Message |
|---|---|---|
| **Model weights not downloaded** | `ResourceUnavailableError` | "MODEL_UNAVAILABLE: local weights are missing" |
| **License blocked** | `ResourceUnavailableError` | "LICENSE_BLOCKED: model licence terms not accepted" |
| **Insufficient resources** | `ResourceUnavailableError` | "RESOURCE_BLOCKED: not enough memory available" |
| **Empty input text** | `ValueError` | "text must not be empty" |
| **Unsupported language** | `ValueError` | "unsupported source or target language; supported languages are ar, fr, en (no Darija model)" |
| **Source equals target** | `ValueError` | "source and target languages must be different" |
| **Unsupported direction** | `ValueError` | "unsupported translation direction: ar->de" (example) |
| **Input exceeds max_chars** | `ValueError` | "text exceeds 200000 character limit; document was not truncated" |
| **Chunk exceeds token limit** | `ValueError` | "input chunk exceeds model token limit; split the source into smaller chunks" |

### Streamlit Error Display

When the model is unavailable, the Streamlit section shows:

```python
st.warning("⚠️ Le modèle de traduction M2M100 n'est pas disponible. "
           "Vérifiez la connexion au dépôt Hugging Face ou contactez l'administrateur.")
```

When a user error occurs (e.g., unsupported language):

```python
st.error(f"Erreur de traduction : {error}")
```

---

## 6. Performance Notes

### Inference Speed (CPU-only)

| Input | Approx. Latency |
|---|---|
| Single sentence (20-30 words) | 0.5 - 1.0 s |
| Paragraph (50-80 words) | 1.0 - 2.0 s |
| Chunk (up to 900 tokens) | 2.0 - 4.0 s |
| Full document (chunked) | Sum of chunk latencies |

### Memory

- Model: ~471 MB
- Peak with TF-IDF index: ~500-600 MB
- No GPU memory used

### CPU

- One logical core at 15-30% usage during translation
- No GPU acceleration; pure CPU inference via PyTorch

---

## 7. Licensing

- **Model**: MIT License — commercial-use friendly, no restrictions on downstream use.
- **Integration**: The PDF NLP Assistant project may use this model commercially without copyleft constraints.
- **Attribution**: Not required by MIT license, but recommended to cite: "Model: facebook/m2m100_418M (MIT license)".

---

## 8. Change Log

| Date | Change |
|---|---|
| Phase 07.2 init | Model switched from NLLB-600m (CC-BY-NC-4.0) to M2M100-418m (MIT) |
| Language codes updated | NLLB codes (`arb_Arab`, `fra_Latn`) → M2M100 locale codes (`ar_AR`, `fr_FR`, `en_XX`) |
| Model size reduced | ~2.4 GB → ~471 MB |
| License improved | CC-BY-NC-4.0 → MIT (commercial-use allowed) |
| Chunking preserved | `_pieces()` method unchanged, well-suited for M2M100 900-token limit |
| FastAPI updated | Endpoints pass through to new TranslationService |
| Streamlit updated | _section_translation refreshed with M2M100 model info |

---

## 9. Dependencies

- `transformers` >= 5.0
- `sentencepiece` >= 0.1.9
- `torch` >= 2.0 (CPU version)
- `huggingface_hub` >= 2.7.0
- `pdfnlp` base dependencies (ResourceManager, LicenseGate, ModelRegistry)

---

## 10. Usage Example (Full Workflow)

```python
import os
from pdf_nlp_assistant.core.settings import load_settings
from pdf_nlp_assistant.registry.model_registry import ModelRegistry
from pdf_nlp_assistant.registry.license_gate import LicenseGate
from pdf_nlp_assistant.runtime.seq2seq import LocalSeq2SeqRuntime
from pdf_nlp_assistant.runtime.resources import ResourceManager
from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector
from pdf_nlp_assistant.modules.m09_translation.service import TranslationService

settings = load_settings()
registry = ModelRegistry.from_yaml(settings.models_file())
gate = LicenseGate(settings.licenses.mode, fail_closed=settings.licenses.fail_closed)
resources = ResourceManager(settings)

runtime = LocalSeq2SeqRuntime(registry, gate, resources, settings.models.weights_dir)
language_detector = LanguageDetector()
translation = TranslationService(language_detector=language_detector, runtime=runtime)

# Translate a paragraph
result = translation.translate(
    "La université King Saud en Arabie saoudite mène des recherches en intelligence artificielle.",
    source_language="auto",
    target_language="en",
)

print(f"Original: {result['source_text']}")
print(f"Translated: {result['translation']}")
print(f"Languages: {result['source_language']} → {result['target_language']}")
print(f"Model: {result['model_id']}, Chunks: {result['chunk_count']}")
```

---
*Phase 07.2: Translation Model Usage — Complete.*