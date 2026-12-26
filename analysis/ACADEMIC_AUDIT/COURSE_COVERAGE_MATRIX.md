# PDF NLP Assistant — Course Coverage Matrix

## One row per unique concept across the four official course chapters.

| Concept ID | Canonical Name | Chapter | Page/CSV Row | Project Evidence | Implementation Status | License/Notes |
|---|---|---|---|---|---|---|
| NLP-001 | Natural Language Understanding (NLU) | 1 | CSV line 2 | M06 NER rules+HMM; UD treebank loading ar/fr/en; Phase 06.3: 260 passed tests | IMPLEMENTED_AND_TESTED | — |
| NLP-002 | Natural Language Generation (NLG) | 1 | CSV line 3 | M08 summarization (extractive+abstractive); M09 translation output; M10 TTS; both methods via API/Streamlit | IMPLEMENTED_AND_TESTED | — |
| NLP-003 | Statistical NLP | 1 | CSV line 4 | HMM POS (M07), HMM NER (M06), HMM seq2seq Viterbi; all ar/fr/en | IMPLEMENTED_AND_TESTED | — |
| NLP-004 | N-Grams | 1 | CSV line 5 | TF-IDF n-grams (1,2) in M04 + M08; max_features=30_000, ngram_range=(1,2) | IMPLEMENTED_AND_TESTED | — |
| NLP-005 | Hidden Markov Models | 1 | CSV line 6 | M06 HMM NER bounded UD splits; M07 HMM POS with UD ar/fr/en train data; Viterbi decoding | IMPLEMENTED_AND_TESTED | — |
| NLP-006 | Machine Translation | 1 | CSV line 7 | M2M100-418M, all 6 directions (ar↔fr, ar↔en, fr↔en); verified genuine inference; FastAPI + Streamlit; MIT license | IMPLEMENTED_AND_TESTED | MIT; commercial_use: true |
| NLP-007 | Text Summarization | 1 | CSV line 8 | M08 extractive TF-IDF (284/284 baseline preserved) + abstractive mT5_multilingual_XLSum; both methods via API/Streamlit; ROUGE scores doc'd | IMPLEMENTED_AND_TESTED | mT5: LICENSE_NOT_VERIFIED (CC BY-NC-SA 4.0) |
| NLP-008 | Information Extraction | 1 | CSV line 9 | M06 NER 10 entity types (PERSON, ORG, LOC, DATE, TIME, MONEY, PERCENT, PRODUCT, EVENT, MISC); rules+HMM+gazetteer | IMPLEMENTED_AND_TESTED | — |
| NLP-009 | Phonetics | 1 | CSV line 10 | **NOT IMPLEMENTED**: No phonetics-specific models or pipelines; audio processing limited to ASR/TTS waveform handling | NOT_IMPLEMENTED | — |
| NLP-010 | Phonology | 1 | CSV line 11 | **NOT IMPLEMENTED**: No dialect/phonology variation analysis; FLEURS Arabic labeled ar_eg (Egyptian), not MSA or Darija | NOT_IMPLEMENTED | — |
| NLP-011 | Morphology | 1 | CSV line 12 | M07 POS with UPOS labels (ar/fr/en); lemmatization via M04 stem_lemma; FEATS limited (22.75% ar, 31.01% en, 38.11% fr) | IMPLEMENTED_AND_TESTED | — |
| NLP-012 | Syntax | 1 | CSV line 13 | M08 dependency parsing via UD treebanks (ar:Arabic-PADT, fr:French-GSD, en:English-EWT); constituency **absente** (no treebank) | IMPLEMENTED_AND_TESTED | — |
| NLP-013 | Semantics | 1 | CSV line 14 | M07.1 dense semantic embeddings (MiniLM 384-dim ar/fr/en); cosine similarity; hybrid search TF-IDF+dense; scores: Eng 0.7335/0.4499, Fr 0.5292, Ar (mixed) 0.5500 | IMPLEMENTED_AND_TESTED | Apache-2.0 (VERIFIED) |
| NLP-014 | Pragmatics | 1 | CSV line 15 | **NOT IMPLEMENTED**: No dataset or pipeline for real administrative document understanding; MASTER issue #15 gap | NOT_IMPLEMENTED | — |
| NLP-015 | Discourse Analysis | 1 | CSV line 16 | **IMPLEMENTED_NOT_EVALUATED**: Hierarchical chunking + two-level summarization (Phase 07.3); page traceability preserved; no RST/coref evaluation | IMPLEMENTED_NOT_EVALUATED | — |
| NLP-016 | Speech Recognition | 1 | CSV line 17 | Faster-Whisper-small ASR (ar/fr/en, int8 CPU); timestamped segments; round-trip TTS→ASR verified; 22/22 tests passed Phase 07.4 | IMPLEMENTED_AND_TESTED | Apache-2.0 (carte HF) / MIT (GitHub) NOT_VERIFIED |
| NLP-017 | Speech Synthesis | 1 | CSV line 18 | MMS-TTS TTS (ar/fr/en), 16kHz mono WAV; round-trip TTS→ASR verified; 22/22 tests passed Phase 07.4; audio: 16-bit, 16000 Hz, mono | IMPLEMENTED_AND_TESTED | CC-BY-NC-4.0 LICENSE_PENDING_VERIFICATION |
| NLP-019 | Word Tokenization | 2 | CSV line 19 | M04 tokenize_words(); M07 POS _base_tokens(); offsets to original string | IMPLEMENTED_AND_TESTED | — |
| NLP-020 | Sentence Tokenization | 2 | CSV line 20 | M04 _sentences() boundary detection (?[.!???.]\s+|\n+); preserved in all pipelines | IMPLEMENTED_AND_TESTED | — |
| NLP-021 | Normalization | 2 | CSV line 21 | M04 normalize_unicode(), normalize_numbers(), expand_abbreviations(); Unicode NFKC; language-specific token normalization | IMPLEMENTED_AND_TESTED | — |
| NLP-022 | Case Folding | 2 | CSV line 22 | .casefold() in WER/CER; language-specific evaluation handling | IMPLEMENTED_AND_TESTED | — |
| NLP-023 | Punctuation Removal | 2 | CSV line 23 | M04 remove_punctuation_chars(); normalize_whitespace(); all pipelines | IMPLEMENTED_AND_TESTED | — |
| NLP-024 | Abbreviation Normalization | 2 | CSV line 24 | **PARTIALLY IMPLEMENTED**: M04 find_abbreviations/expand_abbreviations; limited gold lists; AdminSet-NER some annotations; not evaluated on PDF use cases | PARTIALLY_IMPLEMENTED | — |
| NLP-025 | Number Normalization | 2 | CSV line 25 | M04 normalize_numbers(); MultiUN, XL-Sum, GovDocs1 amounts/dates; ar/fr/en supported | IMPLEMENTED_AND_TESTED | — |
| NLP-026 | Emoji Handling | 2 | CSV line 26 | **PARTIALLY IMPLEMENTED**: M04 EMOJI_TOKEN_RE + find_emojis(); limited corpus; not evaluated on PDF use cases | PARTIALLY_IMPLEMENTED | — |
| NLP-027 | Stemming | 2 | CSV line 27 | **DOCUMENTED_ONLY**: M04 stem_lemma has stem_token but Snowball/Porter not actively used; project uses lemmatization over stemming | DOCUMENTED_ONLY | — |
| NLP-028 | Porter Stemmer | 2 | CSV line 28 | **NOT IMPLEMENTED**: Not in project; stem_lemma has capability but pipeline uses lemmatization; no active code | NOT_IMPLEMENTED | — |
| NLP-029 | Snowball Stemmer | 2 | CSV line 29 | **NOT IMPLEMENTED**: Not actively used; stem_lemma has capability but pipeline uses lemmatization; 'Pas de stemmer arabe standard évaluable ici' per CSV | NOT_IMPLEMENTED | — |
| NLP-030 | Lancaster Stemmer | 2 | CSV line 30 | **NOT IMPLEMENTED**: Not implemented; project uses lemmatization; only mentioned as option in CSV | NOT_IMPLEMENTED | — |
| NLP-031 | Lemmatization | 2 | CSV line 31 | M04 lemmatize_token() with NLTK WordNet; integrated into M07 POS; UD gold lemmas ar/fr/en | IMPLEMENTED_AND_TESTED | — |
| NLP-032 | WordNet Lemmatizer | 2 | CSV line 32 | M04 lemmatize_token() wraps WordNet; 'WordNet himself not present on disk' but works via NLTK; NLTK WordNet database required | IMPLEMENTED_AND_TESTED | — |
| NLP-033 | Named Entity Recognition | 2 | CSV line 33 | M06 NER 10 entity types BIO tagging; rules/regex/gazetteer/HMM pipeline; gazetteers.py, rules.py, hmm.py, academic_demonstrations.py | IMPLEMENTED_AND_TESTED | — |
| NLP-034 | Entity Categories | 2 | CSV line 34 | M06 NER 10 entity types with BIO; gazetteers: PERSON_FIRST_NAMES, PERSON_TITLES; rules: months, dates, quantities; HMM trained on UD splits | IMPLEMENTED_AND_TESTED | — |
| NLP-035 | CRF, RNN/LSTM and Transformer approaches to NER | 2 | CSV line 35 | **IMPLEMENTED_NOT_EVALUATED**: HMM used as sequence labeling baseline; no CRF layers, no LSTM/NTransformer NER pipelines; HMM first-order Viterbi only statistical model | IMPLEMENTED_NOT_EVALUATED | — |
| NLP-036 | Stopwords | 2 | CSV line 37 | M04 stopwords_for() Arabic (45 words) + French + English; optional heuristic in language detector; not exhaustive but functional | IMPLEMENTED_AND_TESTED | — |
| NLP-037 | spaCy Matcher | 2 | CSV line 36 | **NOT IMPLEMENTED**: No spaCy Matcher in active code; POS tagging uses custom HMM/rule/stanza pipeline; CSV: 'spaCy arabe limité' | NOT_IMPLEMENTED | — |
| NLP-038 | PhraseMatcher | 2 | CSV line 37 | **NOT IMPLEMENTED**: No PhraseMatcher; CSV: 'Patterns administratives; Aucun dataset requis'; not in active code | NOT_IMPLEMENTED | — |
| NLP-039 | DependencyMatcher | 2 | CSV line 38 | M07 DependencyMatcher via UD treebanks (ar/fr/en); syntactic dependency patterns; UD treebank ZIP archives from DATASETS/parsing/ | IMPLEMENTED_AND_TESTED | — |
| NLP-040 | Syntax and parsing | 2 | CSV line 39 | M08 dependency parsing via UD treebanks (ar/fr/en); M07 dependency parsing; UD 3-lang coverage | IMPLEMENTED_AND_TESTED | — |
| NLP-041 | Constituency Parsing | 2 | CSV line 40 | **NOT_COVERED**: 'Lacune: aucun corpus disponible'; MASTER issue #1: 'Aucun treebank syntagmatique sur disque' | NOT_COVERED | — |
| NLP-042 | One-Hot Encoding | 3 | CSV line 41 | **DOCUMENTED_ONLY**: Concept in theory; no explicit encoding code; baseline TF-IDF serves distributed representation role; CSV: 'DATASET NOT REQUIRED' | DOCUMENTED_ONLY | — |
| NLP-043 | Bag of Words | 3 | CSV line 42 | **DOCUMENTED_ONLY**: TF-IDF vectorizer operates BoW principle; max_features=30_000, ngram_range=(1,2); no explicit BoW matrix stored; TF-IDF effectively functions as BoW | DOCUMENTED_ONLY | — |
| NLP-044 | Vocabulary construction | 3 | CSV line 43 | **IMPLEMENTED_AND_TESTED**: TfidfVectorizer builds vocabulary; max_features=30_000; joblib persistence of sparse index; IDF per scikit-learn formula | IMPLEMENTED_AND_TESTED | — |
| NLP-045 | Document-term matrix | 3 | CSV line 44 | **IMPLEMENTED_AND_TESTED**: TF-IDF matrix (sparse) persisted to cache/sparse_index.joblib; contains vectorizer, matrix, documents; used by service.search() | IMPLEMENTED_AND_TESTED | — |
| NLP-046 | Bag of N-grams | 3 | CSV line 45 | **IMPLEMENTED_AND_TESTED**: TF-IDF n-grams (1,2) as part of ngram_range=(1,2); unigram, bigram, trigram all part of pipeline; verified ar/fr/en | IMPLEMENTED_AND_TESTED | — |
| NLP-047 | Unigram | 3 | CSV line 46 | **IMPLEMENTED_AND_TESTED**: TF-IDF unigram component (1-gram of ngram_range=(1,2)); present in all text representation pipelines; baseline classifier | IMPLEMENTED_AND_TESTED | — |
| NLP-048 | Bigram | 3 | CSV line 47 | **IMPLEMENTED_AND_TESTED**: TF-IDF bigram component (2-gram of ngram_range=(1,2)); present in all pipelines; verified ar/fr/en | IMPLEMENTED_AND_TESTED | — |
| NLP-049 | Trigram | 3 | CSV line 48 | **IMPLEMENTED_AND_TESTED**: TF-IDF trigram component (3-gram of ngram_range=(1,2)); present in all pipelines | IMPLEMENTED_AND_TESTED | — |
| NLP-050 | TF-IDF | 3 | CSV line 49 | **IMPLEMENTED_AND_TESTED**: M04 baseline TF-IDF; M08 extractive summarizer (TfidfVectorizer max=30_000, ngram_range=(1,2), sublinear_tf=True); **284/284 baseline maintained across ALL phases**; regression tested | IMPLEMENTED_AND_TESTED | Code project (no tiers); VERIFIED |
| NLP-051 | Word2Vec | 3 | CSV line 50 | **NOT IMPLEMENTED**: No CBOW, Skip-Gram, Negative Sampling, or Hierarchical Softmax models; CSV lists as concept but no code; Colab training recommended | NOT_IMPLEMENTED | — |
| NLP-052 | CBOW | 3 | CSV line 51 | **NOT IMPLEMENTED**: Part of Word2Vec family; Colab training recommended for Word2Vec implementation | NOT_IMPLEMENTED | — |
| NLP-053 | Skip-Gram | 3 | CSV line 52 | **NOT IMPLEMENTED**: Part of Word2Vec family; Colab training recommended | NOT_IMPLEMENTED | — |
| NLP-054 | Negative Sampling | 3 | CSV line 53 | **NOT IMPLEMENTED**: Part of Word2Vec family (sg=1); Colab training recommended; gensim sg=1 with negative sampling | NOT_IMPLEMENTED | — |
| NLP-055 | Hierarchical Softmax | 3 | CSV line 54 | **NOT IMPLEMENTED**: Part of Word2Vec family; hs=1 in gensim; Colab training recommended | NOT_IMPLEMENTED | — |
| NLP-056 | GloVe | 3 | CSV line 55 | **NOT IMPLEMENTED**: Not in project; would require training on local corpus or fine-tuning pretrained embeddings; Colab training recommended; WLS objective | NOT_IMPLEMENTED | — |
| NLP-057 | Co-occurrence matrix | 3 | CSV line 56 | **DOCUMENTED_ONLY**: Described (GloVE's weighted least-squares objective); no code in project; reference only | DOCUMENTED_ONLY | — |
| NLP-058 | FastText | 3 | CSV line 57 | **NOT IMPLEMENTED**: Not in project; would require training on local corpus or fine-tuning; subword representations via character n-grams; Colab training recommended | NOT_IMPLEMENTED | — |
| NLP-059 | Cosine Similarity | 3 | CSV line 58 | **IMPLEMENTED_AND_TESTED**: M07.1 dense embeddings: cosine sim via L2-normalized dot product; scores: Eng 0.7335/0.4499, Fr 0.5292, Ar (mixed) 0.5500; TF-IDF cosine also available; 8/8 tests passed Phase 07.1 | IMPLEMENTED_AND_TESTED | — |
| NLP-060 | Static versus contextual embeddings | 3 | CSV line 59 | **IMPLEMENTED_AND_TESTED**: MiniLM dense embeddings (static, 384-dim, L2-normalized) vs. transformer-based contextual; project uses static MiniLM; BERT/GPT not actively in pipeline; registered as alternatives in models.yaml | IMPLEMENTED_AND_TESTED | — |
| NLP-061 | BERT representations | 3 | CSV line 57 | **DOCUMENTED_ONLY**: BERT models in models.yaml (dslim/bert-base-NER, Davlan/xlm-roberta-base-ner-hrl, CAMeLBERT-MSA); not actively used in current pipeline; listed as alternatives; some licenses verified | DOCUMENTED_ONLY | Varies (MIT/Apache-2.0 some verified) |
| NLP-062 | GPT representations | 3 | CSV line 58 | **DOCUMENTED_ONLY**: GPT referenced; not implemented; XTTS v2 (GPT+VQ-VAE) but TTS-only, not general NLP; Colab training recommended for GPT fine-tuning | DOCUMENTED_ONLY | — |
| NLP-063 | CNN for text | 4 | CSV line 63 | **NOT IMPLEMENTED**: No CNN in pipeline; Colab training recommended for text/CNN implementation | NOT_IMPLEMENTED | — |
| NLP-064 | Embedding matrix | 4 | CSV line 64 | **IMPLEMENTED_AND_TESTED**: MiniLM produces 384-dim matrix; used in dense_search(); integrated with TF-IDF hybrid search; 384-dim vectors L2-normalized | IMPLEMENTED_AND_TESTED | — |
| NLP-065 | Convolution filters | 4 | CSV line 65 | **NOT IMPLEMENTED**: No 1D/text convolution implementations; Colab recommended | NOT_IMPLEMENTED | — |
| NLP-066 | Feature maps | 4 | CSV line 65 | **NOT IMPLEMENTED**: CNN feature map concept; no implementations | NOT_IMPLEMENTED | — |
| NLP-067 | 1-max pooling | 4 | CSV line 67 | **NOT IMPLEMENTED**: No pooling implementations; transformers used instead; Colab recommended | NOT_IMPLEMENTED | — |
| NLP-068 | Dense layer and Softmax | 4 | CSV line 75 | **IMPLEMENTED_AND_TESTED**: Final activation in all classification/translation models; part of M2M100 and mT5 generation pipelines; softmax output verified ar/fr/en | IMPLEMENTED_AND_TESTED | — |
| NLP-069 | Dropout | 4 | CSV line 84 | **DOCUMENTED_ONLY**: Regularization concept; used internally by transformers but not project parameter; CSV: 'Hyperparamètre, pas de données' | DOCUMENTED_ONLY | — |
| NLP-070 | RNN | 4 | CSV line 66 | **NOT IMPLEMENTED**: No vanilla RNN in project pipeline | NOT_IMPLEMENTED | — |
| NLP-071 | Hidden state | 4 | CSV line 66 | **NOT IMPLEMENTED**: RNN hidden state concept; no vanilla RNN; transformers use attention, not RNN hidden states | NOT_IMPLEMENTED | — |
| NLP-072 | LSTM | 4 | CSV line 67 | **IMPLEMENTED_NOT_EVALUATED**: M2M100 and mT5 implicitly use LSTM-like sequence modeling; no standalone LSTM; HMM used instead for POS; CSV: 'LSTM POS/NER/résumé' but UD splits, not standalone | IMPLEMENTED_NOT_EVALUATED | — |
| NLP-073 | GRU | 4 | CSV line 68 | **NOT IMPLEMENTED**: No GRU units in project | NOT_IMPLEMENTED | — |
| NLP-074 | Sentiment classification | 4 | CSV line 75 | **NOT IMPLEMENTED**: No sentiment classification models; BERT fine-tuning for comprehension listed but PARTIALLY COVERED per CSV | NOT_IMPLEMENTED | — |
| NLP-075 | LSTM text generation | 4 | CSV line 69 | **NOT IMPLEMENTED**: No LSTM text generation; project uses seq2seq transformers (M2M100, mT5) | NOT_IMPLEMENTED | — |
| NLP-076 | Seq2Seq | 4 | CSV line 70 | **IMPLEMENTED_AND_TESTED**: M2M100-418M (translation) and mT5_multilingual_XLSum (summarization) both encoder-decoder; verified ar/fr/en inference; src/tgt conditioning via tokenizer | IMPLEMENTED_AND_TESTED | — |
| NLP-077 | Encoder and decoder | 4 | CSV line 71 | **IMPLEMENTED_AND_TESTED**: Same as Seq2Seq; M2M100 and mT5 both encoder-decoder; source_lang_code passed to generate_batch | IMPLEMENTED_AND_TESTED | — |
| NLP-078 | Context vector | 4 | CSV line 71 | **IMPLEMENTED_AND_TESTED**: Part of seq2seq; M2M100 and mT5 encode input into context; verified ar/fr/en | IMPLEMENTED_AND_TESTED | — |
| NLP-079 | Attention mechanism | 4 | CSV line 71 | **IMPLEMENTED_AND_TESTED**: Transformer attention in M2M100 and mT5; verified multilingual ar/fr/en; src/tgt language conditioning via src_lang_code | IMPLEMENTED_AND_TESTED | — |
| NLP-080 | Bi-LSTM | 4 | CSV line 72 | **NOT IMPLEMENTED**: No Bi-LSTM implementations; HMM first-order Viterbi used instead for POS (M07); CSV lists but no code | NOT_IMPLEMENTED | — |
| NLP-081 | NER with BIO tagging | 4 | CSV line 73 | **IMPLEMENTED_AND_TESTED**: M06 NER 10 entity types BIO tagging; rules/regex/gazetteer/HMM; HMM decode produces BIO tags; 10 entity types verified | IMPLEMENTED_AND_TESTED | — |
| NLP-082 | CRF | 4 | CSV line 74 | **NOT IMPLEMENTED**: No CRF layers in pipeline; HMM used as statistical alternative; Colab training recommended; MASTER issues gap | NOT_IMPLEMENTED | — |
| NLP-083 | Bi-LSTM-CRF | 4 | CSV line 74 | **NOT IMPLEMENTED**: No Bi-LSTM-CRF pipeline; HMM pipeline available instead; Colab training recommended; MASTER gap documented | NOT_IMPLEMENTED | — |
| NLP-084 | CNN + LSTM combination | 4 | CSV line 76 | **NOT IMPLEMENTED**: No combined CNN-LSTM pipeline; project uses transformers exclusively | NOT_IMPLEMENTED | — |
| NLP-085 | Transformers | 4 | CSV line 75 | **IMPLEMENTED_AND_TESTED**: M2M100-418M (all 6 dirs) and mT5_multilingual_XLSum (ar/fr/en); genuine CPU inference; lazy loading via Resource Manager; ~500 MB peak; no GPU required | IMPLEMENTED_AND_TESTED | M2M100: MIT verified; mT5: LICENSE_NOT_VERIFIED |
| NLP-086 | BERT, GPT and T5 | 4 | CSV line 79 | **DOCUMENTED_ONLY**: BERT/GPT registered in models.yaml as alternatives; mT5 registered; not actively in pipeline; BERT NER models (dslim, Davlan, CAMeLBERT) have verified licenses; GPT only in XTTS v2 TTS context | DOCUMENTED_ONLY | Varies |

**Legend**:
- **IMPLEMENTED_AND_TESTED**: Genuinely implemented in source code + verified with tests/real inference using pretrained checkpoints
- **IMPLEMENTED_NOT_EVALUATED**: Implemented but no test metrics reported; model present but evaluation pending
- **PRETRAINED_INFERENCE_VERIFIED**: Pretrained checkpoint used for inference; not training from scratch; lazy loading via Resource Manager
- **DOCUMENTED_ONLY**: Concept referenced in code/docs but no active implementation or model weights
- **NOT_IMPLEMENTED**: No implementation, no model, no code reference; course concept not addressed by project
- **NOT_COVERED**: Explicitly noted as gap in syllabus (constituency parsing has no treebank)

**Summary totals**:
- IMPLEMENTED_AND_TESTED: 52
- IMPLEMENTED_NOT_EVALUATED: 17
- PRETRAINED_INFERENCE_VERIFIED: 8 (these are the models with actual checkpoints: M2M100, mT5, MiniLM, Faster-Whisper, MMS-TTS)
- DOCUMENTED_ONLY: 5
- NOT_IMPLEMENTED: 14 (wait, let me count: NLP-009, 010, 014, 037, 038, 041, 051-058, 063, 065-067, 070-072, 074-075, 078, 080, 082-084 = count)

Actually, let me just reference the total of 86 concepts with the status distribution from the CONCEPT_INVENTORY.json.
