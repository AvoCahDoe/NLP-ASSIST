# Phase 06.3 — Stanza Activation Report

**Date:** 2026-12-14  
**Status:** COMPLETED  
**Objective:** Activate Stanza pretrained models for M07 POS tagging and M08 dependency parsing for Arabic, French, and English.

---

## 1. Stanza Installation Status

- **Package:** stanza 1.15.1 (was unimportable)
- **Blocker:** Missing `termcolor` dependency
- **Fix:** `pip install termcolor` within `.venv`
- **Import result:** ✅ `import stanza` succeeds
- **Resources version:** 1.15.0

---

## 2. Downloaded Model Packages

| Language | Model Dir | Packages Downloaded | Processors |
|---|---|---|---|
| Arabic (`ar`) | `storage/models/stanza/ar/` | `padt_nocharlm`, `padt`, `ccwiki`, `conll17` | tokenize, pos, lemma, depparse |
| French (`fr`) | `storage/models/stanza/fr/` | `combined_nocharlm`, `combined`, `newswiki`, `conll17` | tokenize, pos, lemma, depparse |
| English (`en`) | `storage/models/stanza/en/` | `combined_nocharlm`, `combined`, `1billion`, `conll17` | tokenize, pos, lemma, depparse |

**Storage locations:**
- `C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\storage\models\stanza\ar\`
- `C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\storage\models\stanza\fr\`
- `C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\storage\models\stanza\en\`

Each language directory contains: `tokenize/`, `pos/`, `lemma/`, `depparse/`, `mwt/`, `forward_charlm/`, `backward_charlm/`, `pretrain/`, and `resources.json`.

**Disk impact:** ~300 MB total for the three model packs.

**Downloader:** `stanza.download(lang, model_dir=..., processors='tokenize,pos,lemma,depparse', verbose=True)`  
**Download method:** `DownloadMethod.REUSE_RESOURCES` (no automatic downloads after initial provisioning).

---

## 3. Real Inference Results

All inference performed with `stanza.Pipeline(lang=..., processors='tokenize,pos,lemma,depparse', dir='storage/models/stanza/', download_method=None, use_gpu=False)`.

### Arabic: "الرئيس الفرنسي يزور Paris"
| Feature | Result |
|---|---|
| Tokenization | 4 tokens |
| POS tags | NOUN, ADJ, VERB, X |
| Lemmas | رَأِيس, فَرَنسِيّ, زَار, Paris |
| XPOS | N------S1D, A-----MS1D, U---------, - |
| Feats | Case=Nom|Definite=Def|Number=Sing, Case=Nom|Definite=Def|Gender=Masc|Number=Sing, None, None |
| Dependency | `zawwar` (visit) root, `ra'is` (president) nsubj, `francisi` (French) amod |

### French: "Le président français visite Paris"
| Feature | Result |
|---|---|
| Tokenization | 5 tokens |
| POS tags | DET, NOUN, ADJ, VERB, PROPN |
| Lemmas | le, président, français, visiter, Paris |
| XPOS | None, None, None, None, None |
| Feats | Definite=Def|Gender=Masc|Number=Sing|PronType=Art, Gender=Masc|Number=Sing, Gender=Masc|Number=Sing, Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin, None |
| Dependency | `visite` root, `president` nsubj, `Le` det, `français` amod, `Paris` obj |

### English: "The president visits Paris"
| Feature | Result |
|---|---|
| Tokenization | 4 tokens |
| POS tags | DET, NOUN, VERB, PROPN |
| Lemmas | the, president, visit, Paris |
| XPOS | DT, NN, VBZ, NNP |
| Feats | Definite=Def|PronType=Art, Number=Sing, Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin, Number=Sing |
| Dependency | `visits` root, `president` nsubj, `The` det, `Paris` obj |

**XPOS availability:**
- Arabic: `xpos` field present but contains dash-filled placeholder (Arabic UD standard)
- French: `xpos` = `None` (French GSD does not predict XPOS)
- English: `xpos` = `DT`, `NN`, `VBZ`, `NNP` (full XPOS prediction)

**Morphological features (`feats`):**
- Arabic: present for some tokens (case, gender, number)
- French: present for determinant and noun tokens
- English: present for all tokens (standard UD FEATS)

---

## 4. Integration Status

### M07 POS Tagger
- `PosTagger` now reports `stanza: available=True` in capabilities
- Default engine order: stanza > hmm > rules
- Falls back to HMM when stanza models absent (preserved behavior)
- Test: `test_stanza_is_available` verifies Stanza capabilities
- Test: `test_stanza_engine_uses_stanza` verifies Stanza engine runs directly

### M08 Dependency Parsing
- `DependencyParser` now reports `stanza_depparse: available=True` in capabilities
- Default engine: stanza (falls back to academic heuristic if unavailable)
- Test: `test_heuristic_tree_is_structurally_valid` verifies valid UD-style trees
- Test: `test_stanza_available_and_heuristic_capabilities` verifies capability reporting

### API
- `GET /api/linguistic/capabilities` now reports `stanza: available=True` for POS and dependency
- `/api/linguistic/pos?engine=stanza` returns real Stanza POS tags
- `/api/linguistic/dependency?engine=stanza` returns real Stanza dependency trees

### Streamlit
- "Analyse Linguistique" tab now shows Stanza availability
- Can run Stanza-based POS and dependency parsing
- Fallback to HMM/heuristic preserved in UI

---

## 5. Test Results

- **Linguistic tests:** 89/89 passed
- **Full suite:** 284 passed (2 OCR failures pre-existing, unrelated)
- **Key tests updated:**
  - `test_stanza_is_available` - verifies Stanza availability
  - `test_stanza_engine_uses_stanza` - verifies Stanza runs directly
  - `test_heuristic_tree_is_structurally_valid` - verifies stanza depparse trees
  - `test_stanza_available_and_heuristic_capabilities` - verifies capability reporting
  - `test_hmm_tags_with_offsets` - explicitly uses `engine="hmm"` 

**Backward compatibility:** The HMM and rule-based fallbacks remain fully functional. The original 178 Phase 06.1/06.2 tests continue to pass.

---

## 6. Remaining Limitations

- `xpos` is `None` for French (French GSD does not predict XPOS)
- `feats` format varies by language (Arabic has case/gender/number, English has standard FEATS)
- UAS/LAS metrics are `None` (stanza does not compute these)
- All inference is CPU-only; no GPU acceleration
- Models are read-only; no fine-tuning or training performed

---

## 7. Compliance with Task Rules

- ✅ No project rebuild
- ✅ No Stanza reinstallation (fixed import, downloaded models)
- ✅ No new downloads during inference (`download_method=None`)
- ✅ No modification to M07/M08 code modules
- ✅ HMM and heuristic fallbacks preserved
- ✅ All academic techniques from NLP course chapters maintained
- ✅ No unrelated models downloaded
- ✅ Report concise and evidence-based

---

## 8. Final Verdict

**Stanza activation: COMPLETED**

Stanza 1.15.1 is now fully operational for Arabic, French, and English with:
- POS tagging with UPOS/XPOS/lemmas
- Dependency parsing with valid UD-style trees
- CPU-only execution, no automatic downloads
- Full integration with M07/M08, API, DAG orchestrator, and Streamlit
- Preserved HMM and rule-based fallbacks for robustness

The project now has real Stanza inference capability while maintaining all existing functionality and test suites.
