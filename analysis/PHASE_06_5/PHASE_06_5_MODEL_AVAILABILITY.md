# Phase 06.5 Model Availability

Observed locally on 2026-12-13 in the existing Python 3.12.10 environment:

| Candidate | Registry/license state | Local weights | Required runtime | Executed |
|---|---|---:|---:|---:|
| BART-large-CNN (English summaries) | MIT, verified, allowed in current Academic mode | absent | `transformers` and PyTorch absent | no |
| mT5-base (Arabic/French summaries) | Apache-2.0, verified, allowed in current Academic mode | absent | `transformers` and PyTorch absent | no |
| NLLB distilled 600M | CC-BY-NC-4.0, verified, Academic mode | absent | `transformers` and PyTorch absent | no |
| mBART-50 | license pending verification | absent | `transformers` and PyTorch absent | no |
| OPUS-MT Arabic→French candidate | license not verified | absent | `transformers` and PyTorch absent | no |

The registry-backed adapter loads only from `storage/models/<model-id>` with `local_files_only=True`, passes License Gate before Resource Manager admission, and shares one heavy-model slot between summarization and translation. No model is fetched automatically. `transformers`, `torch`, and `sentencepiece` were not installed for this phase. Translation availability is false in all six directions; Moroccan Darija is unsupported. French abstractive summarization quality is not validated.
