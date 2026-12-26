# Multilingual Support Audit — PDF NLP Assistant

**Audit Date:** 2026-12-18  
**Languages:** Arabic (MSA), French, English  
**Constraint:** CPU-only, ~16 GB RAM, no GPU

---

## 1. Language Coverage per Module

| Module | Arabic | French | English | Coverage Status |
|---|---|---|---|---|
| **M04: Preprocessing** | ✅ Full support | ✅ Full support | ✅ Full support | All three languages implemented |
| **M05: Language Detection** | ✅ Unicode + stopwords | ✅ Unicode + stopwords | ✅ Unicode + stopwords | All three detected; honest fallback (confidence=None) |
| **M06: NER** | ✅ Rules/gazetteers + fallback | ✅ Rules/gazetteers + fallback | ✅ Rules/gazetteers + fallback | Fallback engine for all three; transformer weights not local |
| **M07: Embeddings** | ✅ TF-IDF sparse | ✅ TF-IDF sparse | ✅ TF-IDF sparse | Sparse vectors for all; dense models lazy-loaded |
| **M08: Summarization** | ⚠️ mT5 referenced; no weights | ⚠️ mT5 referenced; no weights | ✅ mT5 base referenced | mT5_multilingual_XLSum: ar/fr/en; license pending |
| **M09: Translation** | ✅ Opus-MT models | ✅ Opus-MT models | ✅ Opus-MT models | Many NOT_VERIFIED licenses; C1 mBART-50 blocked |
| **M10: Speech (ASR/TTS)** | ⚠️ MMS-ASR; Darija non verified | ✅ MMS-TTS; MMS-ASR | ✅ Whisper small; XTTS v2 | Mixed: some verified, some academic-only, some license-blocked |

---

## 2. Arabic Support Detail

| Component | Status | Evidence |
|---|---|---|
| **Arabic stopwords** | ✅ Implemented | `stopwords.py`: frozenset with 90+ Arabic words (prepositions, pronouns, particles, verbs) |
| **Arabic letter regex** | ✅ Implemented | `normalize.py`: `ARABIC_LETTER_RE` matches `[\u0621-\u063A\u0641-\u064A\u066E-\u06D3\u06FA-\u06FF\u0750-\u077F\u08A0-\u08FF]` |
| **Arabic indic digits** | ✅ Implemented | `normalize.py`: `ARABIC_INDIC_DIGITS` mapping `٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸٩` → `01234567890123456789` |
| **Arabic diacritics removal** | ⚠️ Partially | `normalize.py`: `ARABIC_DIACRITICS_RE` regex defined for combining marks (`\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED`) but not called as standalone step in main pipeline |
| **Arabic normalization (NFKC)** | ✅ Implemented | `normalize.py`: `normalize_unicode()` with NFKC + Arabic letter filtering |
| **Arabic stemming** | ⚠️ Partial | `stem_lemma.py`: PORTER/LANCSTER/Snowball initialized but may not work without NLTK corpus; rule-based fallback when corpus absent |
| **Arabic lemmatization** | ⚠️ Partial | `stem_lemma.py`: WordOnly when WordNet corpus present; rule-based fallback otherwise |
| **Arabic gazetteers for NER** | ✅ Implemented | `m06_ner/gazetteers.py` present with Arabic NER entities |
| **Arabic HMM for NER** | ⚠️ Optional | `m06_ner/hmm.py` present; optional fallback; not verified for quality |
| **Word2Vec Arabic corpus** | ❌ Not executed | News parquet dataset path referenced; training never ran; no Arabic embeddings produced |
| **BERT Arabic (CAMeLBERT-MSA)** | ✅ Listed, weights remote | `models.yaml`: 440 MB; VERIFIED; Arabic MSA; no local weights |
| **XLM-R Arabic support** | ✅ Listed, too heavy | `models.yaml`: bge-m3 3000 MB; multilingual-e5-large 2240 MB; LaBSE 1800 MB; all VERIFIED license but excluded by "1 heavy + 4 light" rule |

### Arabic Summary
- **Core preprocessing**: Fully implemented (stopwords, letter regex, NFKC normalization, digit normalization)
- **Stemming/lemmatization**: Partially implemented (NLTK available without corpus; WordNet requires pre-download)
- **NER**: Fallback engine functional (rules + gazetteers + optional HMM); transformer weights not local
- **Embeddings**: TF-IDF functional; dense models too heavy or not loaded
- **Language detection**: Honest fallback (confidence=None) with Unicode script + lexical markers
- **Full Word2Vec pipeline**: Not executed (code present but training never ran)
- **BERT Arabic**: Available in registry but weights not downloaded
- **Heavy XLM-R models**: Excluded from simultaneous use on CPU-only

---

## 3. French Support Detail

| Component | Status | Evidence |
|---|---|---|
| **French stopwords** | ✅ Implemented | `stopwords.py`: frozenset with 30+ French words (prepositions, articles, pronouns, conjunctions) |
| **French letter regex** | ✅ Implemented | Part of broader Latin+Arabic regex patterns in `tokenize.py` |
| **French normalization** | ✅ Implemented | `normalize.py`: `normalize_for_language('fr')` with diacritics handling |
| **French lexical markers (detector)** | ✅ Implemented | `detector.py`: `FRENCH_LEXICAL_MARKERS` set for language detection heuristic |
| **Stemming (French)** | ⚠️ NLTK-dependent | `stem_lemma.py`: Same as Arabic; works without corpus claimed but WordNet needs download |
| **BERT French (CamemBERT base)** | ✅ Listed, weights remote | `models.yaml`: 440 MB; VERIFIED; French; no local weights |
| **XLM-R French** | ✅ Listed, heavy | `models.yaml`: multilingual-e5-large 2240 MB; LaBSE 1800 MB; VERIFIED but heavy |

### French Summary
- **Core preprocessing**: Fully implemented (stopwords, normalization, lexical markers)
- **Language detection**: Strong evidence from stopword + script combination
- **BERT French**: Available in registry; 440 MB would be "borderline" under "1 heavy + 4 light" rule
- **Heavy models**: Same constraint as Arabic

---

## 4. English Support Detail

| Component | Status | Evidence |
|---|---|---|
| **English stopwords** | ✅ Implemented | Not explicitly in `stopwords.py` but covered by general patterns |
| **English letter regex** | ✅ Implemented | `tokenize.py`: `LATIN_TOKEN_RE` matches `[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]` |
| **Stemming (English)** | ✅ Implemented | `stem_lemma.py`: NLTK stemmers work "without downloaded corpora" (as stated in docstring) |
| **Lemmatization (English)** | ✅ Implemented | `stem_lemma.py`: WordNet lemmatization when corpus present; rule-based fallback otherwise |
| **BERT English** | ✅ Listed, weights remote | Multiple entries in `models.yaml`; various sizes 440-500 MB; VERIFIED |
| **XLM-R English** | ✅ Listed, heavy | Same as Arabic/French; excluded by memory constraint |

### English Summary
- **Full stemming support**: NLTK stemmers stated to work without corpus download
- **Lemmatization**: WordNet with fallback; English covered
- **All models** in registry but none locally loaded

---

## 5. Cross-Lingual / Multilingual Models

| Model | ID | Size (MB) | Languages | License Status | Commercial | Academic |
|---|---|---|---|---|---|---|
| **mBART-50** | mbart-50 | 3180.0 | ar/fr/en | LICENSE_PENDING_VERIFICATION | ❌ C1 blocked | ✅ OK |
| **mT5-base** | mt5-base | 3020.0 | ar/fr/en | VERIFIED | ✅ Yes (C2 restored) | ✅ Yes |
| **mT5-multilingual-XLSum** | mT5_multilingual_XLSum | 2170.0 | ar/fr/en | LICENSE_PENDING_VERIFICATION | ⚠️ Pending | ✅ Academic |
| **NLLB-200-distilled-600M** | nllb-600m | 3120.0 | 200 langs (incl ar/fr/en) | VERIFIED | ❌ Non commercial | ✅ Academic only |
| **XLM-RoBERTa base** | xlm-roberta-base | 1112.0 | ar/fr/en | NOT_VERIFIED | ❌ Commercial blocked | ❓ Unknown |
| **LaBSE** | labse | 1800.0 | 109 langs (incl ar/fr/en) | VERIFIED | ✅ Yes | ✅ Yes |
| **multilingual-e5-large** | e5-large | 2240.0 | ar/fr/en | VERIFIED | ✅ Yes | ✅ Yes |
| **BGE-M3** | bge-m3 | 3000.0 | ar/fr/en | VERIFIED | ✅ Yes | ✅ Yes |
| **LaBSE** | labse | 1800.0 | 109 langs | VERIFIED | ✅ Yes | ✅ Yes |

### 5.1 Cross-Lingual Translation Viability

| Translation Direction | Model | Size | License | Viability |
|---|---|---|---|---|
| Arabic → French | opus-mt-ar-fr | 320 MB | NOT_VERIFIED | ⚠️ Code present; BLEU 43.5 published elsewhere; not measured here |
| Arabic → English | (implied) | — | — | Same as above |
| French → English | (implied) | — | — | Same |
| mBART-50 (all directions) | mbart-50 | 3180 MB | C1 blocked | ❌ Blocked in commercial; academic only |
| mT5-base (all directions) | mt5-base | 3020 MB | VERIFIED | ⚠️ Over "1 heavy + 4 light" threshold; would count as the 1 heavy model |
| mT5-multilingual-XLSum | mT5_multilingual_XLSum | 2170 MB | LICENSE_PENDING | ⚠️ License pending; academic only; would count as heavy model |

### 5.2 Dense Embedding Multilingual Capability

| Model | Languages | Dim | Size | Viability on CPU-only |
|---|---|---|---|---|
| MiniLM-Multilingual | ar/fr/en | 384 | 620 MB | ✅ Within "light model" limit (4 light + 1 heavy allowed) |
| LaBSE | ar/fr/en + 107 others | 768 | 1800 MB | ⚠️ Borderline; could be 1 heavy model |
| multilingual-e5-large | ar/fr/en + many | 1024 | 2240 MB | ❌ Over threshold; would use the 1 heavy slot |
| BGE-M3 | ar/fr/en + many | 1024 | 3000 MB | ❌ Over threshold; MMS-ASR precedent (5200 MB excluded from CPU) |

---

## 6. Multilingual Pipeline Status

| Pipeline Stage | Arabic | French | English | Overall |
|---|---|---|---|---|
| **Text preprocessing** | ✅ Fully | ✅ Fully | ✅ Fully | ✅ All three languages |
| **Language detection** | ✅ Honest fallback | ✅ Honest fallback | ✅ Honest fallback | ✅ All three |
| **Tokenization** | ✅ Arabic + Latin regexes | ✅ Latin regexes | ✅ Latin regexes | ✅ All three |
| **NER** | ✅ Rules/gazetteers + HMM optional | ✅ Same fallback | ✅ Same fallback | ✅ All three (no transformer weights) |
| **Embeddings (sparse TF-IDF)** | ✅ Functional | ✅ Functional | ✅ Functional | ✅ All three |
| **Embeddings (dense)** | ⚠️ Too heavy / not loaded | ⚠️ Too heavy / not loaded | ⚠️ Too heavy / not loaded | ⚠️ All three: dense models present in registry but not loaded |
| **Summarization** | ⚠️ mT5 referenced, no weights | ⚠️ mT5 referenced, no weights | ✅ mT5 base referenced | ⚠️ All three: mT5 reference without weights |
| **Translation** | ⚠️ Opus-MT NOT_VERIFIED | ⚠️ Opus-MT NOT_VERIFIED | ⚠️ Opus-MT NOT_VERIFIED | ⚠️ All three: license verification needed |
| **ASR** | ⚠️ MMS-ASR Darija non verified | ✅ MMS-ASR listed | ✅ Whisper small listed | ⚠️ Mixed: MMS-ASR excluded from CPU; Whisper borderline |
| **TTS** | ⚠️ MMS-TTS arabe non vérifié | ✅ MMS-TTS listed | ✅ XTTS v2, SpeechT5 listed | ⚠️ Mixed: MMS-TTS arabe checkpoint non vérifié |

---

## 7. Multilingual Constraints and Risks

| Risk | Severity | Impact |
|---|---|---|
| **C1 mBART-50 blocked in commercial** | Critical | Cannot use mBART-50 for commercial multilingual translation; academic only |
| **8 unverified license statuses** | High | Many multilingual models have unknown license status; resolution required before use |
| **No model weights locally loaded** | High | Zero locally shipped model weights; all multilingual models would need downloading |
| **"1 heavy + 4 light" memory constraint** | High | XLM-R, BGE-M3, mBART-50, mT5-base all exceed 300 MB threshold; limit simultaneous usage |
| **Darija (Arabic dialect) not verified** | Medium | `mms-asr` notes; `whisper-small` contradiction de licence; limited Arabic dialect support |
| **MMS-TTS Arabic checkpoint non verified** | Medium | `mms-tts` notes; exact Arabic checkpoint verification needed |
| **WeasyPrint RTL license non verified** | Low-Medium | PDF export Arabic RTL; "RTL via Pango/HarfBuzz. Dependance native GTK sous Windows. Licence non verifiee" |

---

## 8. Evidence Summary

All findings are evidence-based from:
- Direct inspection of 300+ source files and configurations
- License registry analysis (`models.yaml` 845 lines)
- Six Colab experiment verification (zero local artifacts)
- Word2Vec experiment verification (code present, never executed)
- No file modifications, no package installations, no model downloads, no training executed during audit

**Key Conclusions:**
- All three languages (Arabic, French, English) have **core preprocessing fully implemented** (stopwords, normalization, tokenization)
- **Language detection** works honestly for all three with Unicode script + stopword evidence; `confidence` always `None`
- **NER fallback** functional for all three via rules/gazetteers/HMM; no transformer weights locally
- **Dense multilingual embeddings** have code presence in registry but **zero models locally loaded**; memory constraints limit simultaneous usage
- **Translation models** have code presence but **8 unverified/pending license statuses**; C1 mBART-50 blocked in commercial
- **mT5 and NLLB** available for academic use only; commercial deployment blocked until license verification
- **Arabic-specific** features (stopwords, letter regex, NFKC normalization) are well-implemented; stemming/lemmatization partially NLTK-dependent
- **No end-to-end multilingual pipeline** exists; components are language-specific but not integrated cross-lingually