# Phase 06.5 Evaluation

## Summarization

Extractive TF-IDF sentence ranking evaluated on deterministic 50-example samples (seed 2026) from each local test split. Output was limited to five sentences. Scores are mean ROUGE F1 from local whitespace/Unicode-word tokenization with no stemming; they are indicative sample results, not a full benchmark run.

| Dataset / language | Test rows | Evaluated | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| XSum / English | 11,334 | 50 | 0.137 | 0.024 | 0.092 |
| CNN/DailyMail / English | 11,490 | 50 | 0.267 | 0.117 | 0.180 |
| XL-Sum / Arabic | 4,689 | 50 | 0.098 | 0.023 | 0.066 |

Actual method: `extractive_tfidf_sentence_ranking`; no BART or mT5 inference occurred. No verified French summarization evaluation set was available. The Arabic benchmark is small-sample and lower lexical overlap; no quality claim beyond this sample is made.

## Machine translation

No translation model was executable locally. BLEU and chrF were therefore **not calculated** for Arabic↔English or Arabic↔French. FLORES dev (997 rows) and devtest (1,012 rows) were schema-checked only; neither was used for training, and devtest was not evaluated. MultiUN is incomplete locally and was not used. Tatoeba was not used.
