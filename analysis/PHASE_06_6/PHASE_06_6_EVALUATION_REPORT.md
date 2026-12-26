# Phase 06.6 — Evaluation

No speech model inference or dataset evaluation was performed because no compatible local ASR/TTS weights or ASR runtime were found. Therefore, no corpus WER/CER or TTS quality results are claimed.

Implemented WER and CER helpers and optional Arabic scoring normalization (NFKC; remove Arabic diacritics/tatweel; normalize alef variants, `ى→ي`, `ة→ه`; remove punctuation; collapse whitespace). Raw transcript text remains unchanged. Unit examples validate these helpers; they are not model evaluation.

FLEURS Parquet files are locally available for `ar_eg`, `fr_fr`, and `en_us`; `ar_eg` is Egyptian Arabic, not Darija. DVOICE v2 archive is present but not extracted, and its prior audit identified clip-base leakage. LibriSpeech selected archives are present but not extracted. No archive was extracted and no dataset was used for scoring.
