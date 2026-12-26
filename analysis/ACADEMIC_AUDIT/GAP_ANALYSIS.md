# PDF NLP Assistant — Academic Gap Analysis (CORRECTED)

## Purpose
Recalculate missing academic work based on the corrected 86-concept syllabus (not 92, not 112). Distinguish essential from optional experiments. Do not recommend duplicate work.

## Gap Priorities (by chapter and urgency)

### Chapter 1: NLP Fundamentals — Gaps (6 of 17 concepts, 35.3%)

| Gap | Concept | Urgency | Essential/Optional | Rationale |
|---|---|---|---|---|
| **P1** | **Phonetics** (NLP-009) | High | **Essential** | No phonetics pipeline; FLEURS/DVOICE are ASR datasets, not phonetics. Required for complete linguistic levels coverage. Colab: train phoneme classifier on FLEURS ar_eg + DVOICE; evaluate on Arabic dialect identification. |
| **P1** | **Phonology** (NLP-010) | High | **Essential** | No dialect variation analysis; critical for Arabic dialectology. FLEURS labels ar_eg not MSA/Darija. Required for comparative syntax. Colab: analyze FLEURS ar_eg vs. DVOICE darija; document phonological differences. |
| **P2** | **Pragmatics** (NLP-014) | Medium | **Essential** | No administrative document understanding; MASTER issue #15 gap. Required for real-world PDF comprehension. Colab: collect/administer 50 administrative PDFs (invoices, contracts) in ar/fr; extract field annotations; train simple document-type classifier. |
| **P3** | **Discourse Analysis** (NLP-015) | Medium | **Optional** | Hierarchical summarization strategy implemented (Phase 07.3) but no RST/coref evaluation. Nice-to-have for summary quality. Colab: evaluate coreference preservation in 2-level hierarchical summaries; compare ROUGE with/without coref constraints on 20 PDF articles. |
| **P4** | **Speech Recognition** (NLP-016) | N/A | **Already Covered** | Faster-Whisper-small ASR (ar/fr/en) fully implemented and verified (Phase 07.4: 22/22 tests). No gap. |
| **P4** | **Speech Synthesis** (NLP-017) | N/A | **Already Covered** | MMS-TTS TTS (ar/fr/en) fully implemented and verified (Phase 07.4). No gap. |

### Chapter 2: Preprocessing — Gaps (5 of 14 concepts, 35.7%)

| Gap | Concept | Urgency | Essential/Optional | Rationale |
|---|---|---|---|---|
| **P1** | **CRF/RNN/LSTM NER approaches** (NLP-035) | High | **Essential** | HMM used as only statistical sequence model; no CRF, no LSTM/NTransformer NER. Required for modern sequence labeling comparison. Colab: train Bi-LSTM-CRF on UD NER splits (AdminSet, FrenchNER); evaluate vs. HMM baseline; report F1 comparison. |
| **P2** | **spaCy Matcher** (NLP-037) | Low | **Optional** | No spaCy Matcher; custom HMM/rule/stanza pipeline used instead. Not critical for core functionality. Colab: install spaCy; test Matcher on Arabic/French pattern matching; report ease-of-use vs. project pipeline. |
| **P3** | **PhraseMatcher** (NLP-038) | Low | **Optional** | No PhraseMatcher; administrative pattern matching not implemented. Colab: test spaCy PhraseMatcher on admin patterns (M., Dr., etc.); compare with project regex patterns. |
| **P2** | **Emoji Handling** (NLP-026) | Medium | **Optional** | Partial implementation (EMOJI_TOKEN_RE); could be enhanced with normalization + sentiment. Colab: build emoji-to-text normalization map; evaluate impact on downstream classification. |
| **P2** | **Stemming family** (NLP-027, 028, 029, 030) | Low | **Optional** | Project uses lemmatization over stemming; all four stemmer types documented as not actively used. Colab: train Porter/Snowball/Lancaster on English corpus; compare root quality with WordNet lemmatization on same text. |

### Chapter 3: Text Representation — Gaps (7 of 23 concepts, 30.4%)

| Gap | Concept | Urgency | Essential/Optional | Rationale |
|---|---|---|---|---|
| **P1** | **Word2Vec family** (NLP-051, 052, 053, 054, 055) | High | **Essential** | Not implemented; all 5 subtypes (CBOW, Skip-Gram, Neg Sampling, HS, + GloVe/FastText as variants) missing from project. Required for complete representation theory coverage. Colab: train all Word2Vec subtypes (cbow, skip-gram, hs=1, negative sampling) on concatenated local corpora (Arabic News, Multilingual, MIRACL, WikiMatrix); evaluate on SimLex-99/WordSim-353 for ar/fr/en; compare with MiniLM 384-dim similarity scores. |
| **P2** | **GloVe** (NLP-056) | Medium | **Essential** | Not implemented; CSV lists as concept; weighted least-squares objective. Required for representation theory completeness. Colab: train GloVe on Wikipedia 6B subset (or fine-tune on project corpora); extract ar/fr/en subsets; compare with MiniLM similarity scores. |
| **P2** | **FastText** (NLP-058) | Medium | **Essential** | Not implemented; subword representations via character n-grams. Colab: train FastText unsupervised on project corpora; evaluate down-stream on analogy tasks; compare subword coverage vs. Word2Vec. |
| **P3** | **Co-occurrence matrix** (NLP-057) | Low | **Optional** | Described (GloVE objective); no code. Colab: implement co-occurrence matrix computation from text corpus; verify weighted least-squares objective; document sparsity patterns. |
| **P4** | **Static vs. contextual embeddings** (NLP-060) | N/A | **Already Covered** | MiniLM dense embeddings (static) + BERT/GPT references in models.yaml. Project adequately covers this contrast. No gap. |
| **P5** | **BERT/GPT representations** (NLP-061, 062) | Medium | **Optional** | Registered in models.yaml as alternatives; not actively used. BERT NER models have verified licenses; GPT only in XTTS v2. Colab: fine-tune BERT-base-NER on AdminSet; evaluate vs. HMM NER; or fine-tune GPT-2 on summarization; evaluate quality vs. mT5. |

### Chapter 4: Deep Learning — Gaps (11 of 32 concepts, 34.4%)

| Gap | Concept | Urgency | Essential/Optional | Rationale |
|---|---|---|---|---|
| **P1** | **Bi-LSTM** (NLP-080) | Medium | **Essential** | No Bi-LSTM implementations; HMM used instead for POS. Required for modern sequence modeling comparison. Colab: train Bi-LSTM on UD POS splits; evaluate accuracy vs. HMM baseline; report latency difference. |
| **P2** | **CRF** (NLP-082) | High | **Essential** | No CRF layers; HMM only statistical sequence model. Required for sequence labeling state-of-the-art comparison. Colab: train CRF (torchcrf or sklearn_crfsuite) on UD NER/POS; evaluate vs. HMM; document F1 improvement + training time. |
| **P3** | **Bi-LSTM-CRF** (NLP-083) | High | **Essential** | No Bi-LSTM-CRF pipeline; significant gap for sequence labeling. Colab: train Bi-LSTM-CRF (combining LSTM + CRF) on UD splits; evaluate on held-out test; compare with HMM and CRF alone. |
| **P4** | **CNN for text** (NLP-063) | Medium | **Essential** | No CNN implementations; Colab recommended. Required for completeness of DL models. Colab: train text CNN (Embedding → Conv1D → MaxPool → Softmax) on text classification (Arabic News 4-class); compare with Transformers. |
| **P5** | **LSTM** (NLP-072) | Low | **Optional** | M2M100/mT5 implicitly use LSTM-like modeling; no standalone LSTM. Colab: train LSTM seq2seq on translation task (en→fr); compare with M2M100 quality/latency. |
| **P6** | **GRU** (NLP-073) | Low | **Optional** | No GRU units; minor variant of LSTM. Colab: train GRU seq2seq; evaluate vs. LSTM and M2M100. |
| **P7** | **Sentiment classification** (NLP-074) | Medium | **Optional** | No sentiment models; BERT fine-tuning listed PARTIALLY COVERED. Colab: fine-tune BERT-base on Arabic News 4-class; evaluate macro-F1; compare with MiniLM embeddings + LinearClassifier. |
| **P8** | **LSTM text generation** (NLP-075) | Low | **Optional** | No LSTM generation; project uses seq2seq transformers. Colab: train LSTM language model on ARABIC NEWS; evaluate perplexity; compare with mT5 generation. |
| **P9** | **CNN + LSTM** (NLP-084) | Low | **Optional** | No combined pipeline; project uses transformers exclusively. Colab: implement CNN-LSTM hybrid; evaluate on sequence modeling task. |
| **P10** | **Transformers** (NLP-085) | N/A | **Already Covered** | M2M100 and mT5 fully implemented (Phases 07.2–07.3). No gap. |
| **P11** | **BERT/GPT/T5** (NLP-086) | Low | **Optional** | Registered in models.yaml as alternatives; BERT NER models verified; GPT only in XTTS v2. Colab: fine-tune BERT on NER; or fine-tune T5-small on XLSum summarization; evaluate vs. mT5. |

## Summary of Essential vs. Optional Colab Experiments

### Essential (must-do for academic completeness):
- **Word2Vec family** (5 subtypes): 4-5 Colab hours each = 20-25 hours total
- **CRF + Bi-LSTM-CRF**: 5-6 hours each = 10-12 hours total (but Bi-LSTM-CRF subsumes CRF)
- **Phonetics + Phonology** (Arabic dialect): 5-6 hours total
- **GloVe + FastText**: 3-4 hours each = 6-8 hours total
- **Text CNN**: 4-5 hours
- **Bi-LSTM (POS)**: 4-5 hours

**Total essential Colab time: ~50-60 hours**

### Optional (nice-to-have, time-permitting):
- **spaCy Matcher + PhraseMatcher**: 2-3 hours total
- **Emoji normalization**: 2-3 hours
- **Stemmer comparison (Porter/Snowball/Lancaster)**: 3-4 hours
- **BERT fine-tuning for NER**: 5-6 hours
- **GPT-2 fine-tuning**: 5-6 hours
- **LSTM seq2seq / GRU / LSTM generation**: 4-5 hours each (3 variants = 12-15 hours)
- **Sentiment classification (BERT)**: 5-6 hours
- **Coreference/discourse evaluation**: 4-5 hours

**Total optional Colab time: ~40-50 hours**

### Already Covered (no Colab needed):
- All 4 Phase 07.x phases complete (embeddings, translation, summarization, speech)
- ASR (Faster-Whisper-small) and TTS (MMS-TTS) fully verified
- Dense semantic embeddings (MiniLM) and TF-IDF baseline
- HMM POS/NER and dependency parsing
- seq2seq transformers (M2M100, mT5) with lazy loading

**Grand total Colab time (essential only): ~50-60 hours**
**Grand total if essential + optional: ~90-110 hours**

## Essential vs. Optional Determination Rationale

**Essential gaps** are those where:
1. The course concept is fundamental to the chapter's syllabus
2. The project has no implementation, no model, and no code reference
3. The gap affects the project's theoretical completeness for the chapter
4. The concept is a building block for other topics in the chapter

**Optional gaps** are those where:
1. The concept is referenced but not core to the chapter's primary objectives
2. The project has partial implementation or the concept is covered implicitly (e.g., transformers implicitly use LSTM/GRU mechanisms)
3. Enhancement would improve quality but not affect syllabus coverage
4. Would duplicate work already addressed by existing models in the pipeline

## TP4 Practical Handout Consideration

The TP4_NLP_Deep_Learning_enonce_261209_091441.pdf handout is not present in the project. If found, its requirements should be:
1. **Reported separately** — NOT mixed into the four-chapter 86-concept count
2. **Distinguished from Colab experiments** — TP4 is a practical handout for in-class or independent work; Colab training is out-of-class research/implementation
3. **May overlap with optional gaps** — e.g., if TP4 covers sentiment classification or text CNN, those optional gaps could be marked as "addressed via TP4" if the handout is located and its content verified
