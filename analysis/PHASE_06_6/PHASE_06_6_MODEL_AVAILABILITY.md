# Phase 06.6 — Model Availability

Availability was checked locally; no weights or dependencies were installed or downloaded.

| Capability | Local state | Result |
|---|---|---|
| Whisper-small ASR | No local model weights; `faster_whisper` absent | `MODEL_UNAVAILABLE`; Faster-Whisper CPU/int8 adapter is lazy |
| SpeechT5 English TTS | No model, vocoder, speaker embedding, or `transformers`; `torch` is installed | `MODEL_UNAVAILABLE`; local-only adapter |
| MMS ASR | No local weights; registry candidate is CUDA-only | Unavailable on configured CPU path |
| MMS TTS | No local weights or adapter | Unavailable |
| XTTS-v2 | CPML non-commercial restriction; disabled by default | Not enabled |
| XLS-R | No registry entry, adapter, runtime, or local weights | Unavailable |

PyAV, soundfile, and FFmpeg are absent. WAV PCM is supported directly. MP3, FLAC, and M4A require an installed compatible decoder; uploads fail clearly when decoding is unavailable. Moroccan Darija has no verified local ASR or TTS model and is not treated as Egyptian Arabic.
