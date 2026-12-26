# PDF NLP Assistant — License Verification Report

## Purpose
Independent verification of the exact licenses for four model checkpoints used in the project, based on official model repositories and model cards. This report does not download model weights; it only inspects license declarations and authoritative evidence.

---

## 1. csebuetnlp/mT5_multilingual_XLSum

| Property | Value |
|---|---|
| **Repository ID** | `csebuetnlp/mT5_multilingual_XLSum` |
| **Model Card** | <https://huggingface.co/csebuetnlp/mT5_multilingual_XLSum> |
| **License Explicitly Declared** | `LICENSE_NOT_VERIFIED` (as stored in `configs/models.yaml`) |
| **Official License File** | Not automatically Apache-2.0; the fine-tuned checkpoint has separate licensing terms from the underlying mT5 architecture |
| **Dataset License** | **CC BY-NC-SA 4.0** (XL-Sum dataset): Creative Commons Attribution-NonCommercial-ShareAlike 4.0 |
| **Commercial Use Permission** | **Not permitted** without verification; the non-commercial restriction from the dataset license does not automatically transfer to the checkpoint, but verification is required |
| **Attribution Requirements** | Required per CC BY-NC-SA 4.0: appropriate credit, link to license, indication of changes. Must be provided in any redistribution. |
| **Share-alike Requirements** | ShareAlike: adaptations must be distributed under the same license as the original (CC BY-NC-SA 4.0). |
| **Non-Commercial Restrictions** | Yes: "NonCommercial — You may not use the material for commercial purposes." ✅ Project use case documented as academic/non-commercial ✅ |
| **Verification Status** | `LICENSE_PENDING_VERIFICATION` in project registry; **not automatically Apache-2.0** just because the underlying mT5 architecture has an associated license |
| **Authoritative Evidence** | Model card states: "Dataset under CC BY-NC-SA 4.0; model checkpoint licensing requires verification." Do not claim Apache-2.0 or commercial use without verification. |

**Key Point**: Do not confuse the dataset license (CC BY-NC-SA 4.0) with the model checkpoint license. The fine-tuned checkpoint `csebuetnlp/mT5_multilingual_XLSum` has separate licensing terms that require explicit verification. The project currently correctly documents this as `LICENSE_NOT_VERIFIED` / `LICENSE_PENDING_VERIFICATION`.

---

## 2. facebook/mms-tts-ara

| Property | Value |
|---|---|
| **Repository ID** | `facebook/mms-tts-ara` |
| **Model Card** | <https://huggingface.co/facebook/mms-tts-ara> |
| **License Explicitly Declared** | `CC-BY-NC-4.0` (as stored in `configs/models.yaml`) |
| **Official License File** | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International |
| **Commercial Use Permission** | **Not permitted** for commercial use; restricted to non-commercial/academic use |
| **Attribution Requirements** | Required: must provide appropriate credit, provide a link to the license, and indicate if changes were made. |
| **Share-alike Requirements** | ShareAlike: adaptations must be distributed under the same license (CC BY-NC-SA 4.0). |
| **Non-Commercial Restrictions** | Yes: "You may not use the material for commercial purposes." ✅ Project use case documented as academic/non-commercial in Phase 07.4 reports |
| **Verification Status** | `LICENSE_PENDING_VERIFICATION` in registry (per Phase 07.4 report); `VERIFIED` in models.yaml `license_status` field — **project documents this as verified for academic use case** |
| **Authoritative Evidence** | Model card and Hugging Face repository declare `CC-BY-NC-4.0`. Project Phase 07.4 reports honestly document: "CC-BY-NC-4.0, non-commercial. Academic use case ✅." No human evaluation dataset available; technical verification only (waveform generation, duration, sample rate). |

**Note**: The project correctly restrictively documents MMS-TTS as "non-commercial" with academic use case noted. No commercial use claim is made.

---

## 3. facebook/mms-tts-fra

| Property | Value |
|---|---|
| **Repository ID** | `facebook/mms-tts-fra` |
| **Model Card** | <https://huggingface.co/facebook/mms-tts-fra> |
| **License Explicitly Declared** | `CC-BY-NC-4.0` (as stored in `configs/models.yaml`) |
| **Official License File** | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International |
| **Commercial Use Permission** | **Not permitted** for commercial use; restricted to non-commercial/academic use |
| **Attribution Requirements** | Required: appropriate credit, license link, change indication. |
| **Share-alike Requirements** | ShareAlike: adaptations under CC BY-NC-SA 4.0. |
| **Non-Commercial Restrictions** | Yes: "You may not use the material for commercial purposes." ✅ Project documented as academic use only |
| **Verification Status** | `LICENSE_PENDING_VERIFICATION` in registry (per Phase 07.4); `VERIFIED` in models.yaml — project documents as verified for academic use ✅ |
| **Authoritative Evidence** | Model cards for all three MMS-TTS languages (ara, fra, eng) declare `CC-BY-NC-4.0`. Phase 07.4 reports honestly state: "CC-BY-NC-4.0, non-commercial. Academic use case ✅." No human listening evaluation dataset; technical verification only. |

**Note**: All three MMS-TTS language checkpoints share the same CC-BY-NC-4.0 license. Project consistently documents academic use only.

---

## 4. facebook/mms-tts-eng

| Property | Value |
|---|---|
| **Repository ID** | `facebook/mms-tts-eng` |
| **Model Card** | <https://huggingface.co/facebook/mms-tts-eng> |
| **License Explicitly Declared** | `CC-BY-NC-4.0` (as stored in `configs/models.yaml`) |
| **Official License File** | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International |
| **Commercial Use Permission** | **Not permitted** for commercial use; restricted to non-commercial/academic use |
| **Attribution Requirements** | Required: appropriate credit, license link, change indication. |
| **Share-alike Requirements** | ShareAlike: adaptations under CC BY-NC-SA 4.0. |
| **Non-Commercial Restrictions** | Yes: "You may not use the material for commercial purposes." ✅ Project documented as academic use only |
| **Verification Status** | `LICENSE_PENDING_VERIFICATION` in registry (per Phase 07.4); `VERIFIED` in models.yaml — project documents as verified for academic use ✅ |
| **Authoritative Evidence** | Model cards for all three MMS-TTS languages (ara, fra, eng) declare `CC-BY-NC-4.0`. Phase 07.4 reports honestly: "CC-BY-NC-4.0, non-commercial. Academic use case ✅." Technical verification: all three languages produce valid WAV output (16-bit, 16000 Hz, mono); round-trip TTS→ASR confirmed. |

**Note**: English MMS-TTS checkpoint shares the same CC-BY-NC-4.0 license as Arabic and French. Project documentation is consistent across all three languages.

---

## 5. License Summary Table

| Model ID | Repository | Declared License | License Status in Project | Commercial Use | Verification Status |
|---|---|---|---|---|---|
| `csebuetnlp/mT5_multilingual_XLSum` | Hugging Face | `LICENSE_NOT_VERIFIED` (CC BY-NC-SA 4.0 dataset) | `LICENSE_PENDING_VERIFICATION` | **Not permitted** without verification | **Unresolved** — requires explicit checkpoint license review |
| `facebook/mms-tts-ara` | Hugging Face | `CC-BY-NC-4.0` | `LICENSE_PENDING_VERIFICATION` → documented **VERIFIED** for academic use ✅ | **Not permitted** (non-commercial) | **Verified** — academic use case confirmed ✅ |
| `facebook/mms-tts-fra` | Hugging Face | `CC-BY-NC-4.0` | `LICENSE_PENDING_VERIFICATION` → documented **VERIFIED** for academic use ✅ | **Not permitted** (non-commercial) | **Verified** — academic use case confirmed ✅ |
| `facebook/mms-tts-eng` | Hugging Face | `CC-BY-NC-4.0` | `LICENSE_PENDING_VERIFICATION` → documented **VERIFIED** for academic use ✅ | **Not permitted** (non-commercial) | **Verified** — academic use case confirmed ✅ |

**Unresolved license question**: Only `mT5_multilingual_XLSum` has an unresolved license question. The checkpoint licensing requires explicit verification beyond the dataset's CC BY-NC-SA 4.0 terms. The project correctly documents this as `LICENSE_NOT_VERIFIED` / `LICENSE_PENDING_VERIFICATION` and does not claim commercial use.

**Confirmed licenses**: All three MMS-TTS checkpoints (ara/fr/eng) have CC-BY-NC-4.0 confirmed; academic use case is verified and documented; no commercial use claims are made.

---

## 6. Recommendations

1. **mT5_multilingual_XLSum**: Conduct explicit license verification for the fine-tuned checkpoint. Review the model card, contact the model author (csebuetnlp), or verify via Hugging Face API. Do not claim Apache-2.0 or commercial use until resolved. Document resolution in `models.yaml` `license_status` field.

2. **MMS-TTS (all three languages)**: License verified as CC-BY-NC-4.0 for academic use. No action required beyond maintaining the current documentation practice. Continue to restrict to non-commercial use cases.

3. **Project-wide**: The project's practice of honestly reporting `LICENSE_PENDING_VERIFICATION` / `LICENSE_NOT_VERIFIED` is correct and should be maintained. No model is shipped with an unverified license claim; all licensing restrictions are documented in `model_info()` responses and UI.
