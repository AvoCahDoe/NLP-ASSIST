"""Chunked M2M100 local inference; unavailable weights produce explicit errors."""

from __future__ import annotations

import re
from typing import Any

from pdf_nlp_assistant.core.errors import ResourceUnavailableError
from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector
from pdf_nlp_assistant.runtime.seq2seq import LocalSeq2SeqRuntime

# M2M100's tokenizer uses ISO language codes and maps them to its special tokens.
LANGUAGE_CODES = {"ar": "ar", "fr": "fr", "en": "en"}
M2M100_CODE_NAMES = {"ar": "Arabic", "fr": "French", "en": "English"}

PAGE_MARKER = re.compile(r"(?m)^---\s*Page\s+(\d+)\s*---\s*$")


class TranslationService:
    DIRECTIONS = (("ar", "fr"), ("fr", "ar"), ("ar", "en"), ("en", "ar"), ("fr", "en"), ("en", "fr"))
    MODEL_ID = "m2m100-418m"
    NLLB_MODEL_ID = "nllb-600m"
    NLLB_LANGUAGE_CODES = {"ar": "arb_Arab", "fr": "fra_Latn", "en": "eng_Latn"}

    def __init__(self, *, language_detector: LanguageDetector, runtime: LocalSeq2SeqRuntime, max_chars: int = 200_000, chunk_chars: int = 1500, batch_size: int = 4, max_chunks: int = 500) -> None:
        self.language_detector, self.runtime = language_detector, runtime
        self.max_chars, self.chunk_chars, self.batch_size, self.max_chunks = max_chars, chunk_chars, batch_size, max_chunks

    def _model_status(self, model_id: str, *, allow_swap: bool = False) -> dict[str, Any]:
        status = self.runtime.availability(model_id)
        if (
            allow_swap
            and status.get("reason") == "RESOURCE_HEAVY_SLOT_BUSY"
            and getattr(self.runtime, "loaded_id", None) not in {None, model_id}
        ):
            self.runtime.unload()
            status = self.runtime.availability(model_id)
        registry = getattr(self.runtime, "registry", None)
        record = registry.maybe_get(model_id) if registry is not None else None
        if record is not None and record.license_status != "VERIFIED":
            status = {
                **status,
                "available": False,
                "reason": f"LICENSE_{record.license_status}: checkpoint license is not verified",
            }
        return status

    def _available_translation_model(
        self, source: str, target: str, preferred_model_id: str | None = None
    ) -> tuple[str, dict[str, str] | None]:
        if preferred_model_id is not None:
            model_codes = {
                self.NLLB_MODEL_ID: self.NLLB_LANGUAGE_CODES,
                self.MODEL_ID: LANGUAGE_CODES,
                "opus-mt-ar-fr": None,
            }
            if preferred_model_id not in model_codes:
                raise ValueError(f"unsupported translation model: {preferred_model_id}")
            if preferred_model_id == "opus-mt-ar-fr" and (source, target) != ("ar", "fr"):
                raise ValueError("opus-mt-ar-fr supports Arabic to French only")
            status = self._model_status(preferred_model_id, allow_swap=True)
            if not status.get("available"):
                raise ResourceUnavailableError(
                    str(status.get("reason") or "MODEL_UNAVAILABLE"),
                    details={"reason": "MODEL_UNAVAILABLE", "model_id": preferred_model_id},
                )
            return preferred_model_id, model_codes[preferred_model_id]
        candidates = (
            (self.NLLB_MODEL_ID, self.NLLB_LANGUAGE_CODES),
            (self.MODEL_ID, LANGUAGE_CODES),
        )
        for model_id, language_codes in candidates:
            if self._model_status(model_id, allow_swap=True).get("available"):
                return model_id, language_codes
        if (
            (source, target) == ("ar", "fr")
            and self._model_status("opus-mt-ar-fr", allow_swap=True).get("available")
        ):
            return "opus-mt-ar-fr", None
        raise ResourceUnavailableError(
            "MODEL_UNAVAILABLE: no verified local translation checkpoint is ready",
            details={
                "reason": "MODEL_UNAVAILABLE",
                "model_id": self.NLLB_MODEL_ID,
                "candidates": [
                    self._model_status(model_id)
                    for model_id, _ in candidates
                ] + [self._model_status("opus-mt-ar-fr")],
            },
        )

    def _pieces(self, text: str) -> list[dict[str, Any]]:
        pieces: list[dict[str, Any]] = []
        markers = list(PAGE_MARKER.finditer(text))
        spans = []
        if markers:
            for i, match in enumerate(markers):
                end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
                spans.append((int(match.group(1)), text[match.end():end]))
                if i == 0 and text[:match.start()].strip():
                    spans.insert(0, (None, text[:match.start()]))
        else:
            spans = [(None, text)]
        for page, content in spans:
            paragraphs = content.split("\n\n")
            for para_index, paragraph in enumerate(paragraphs):
                if not paragraph.strip():
                    pieces.append({"page_number": page, "paragraph_index": para_index, "text": "", "translate": False})
                    continue
                sentences = re.split(r"(?<=[.!??ﷻ])\s+", paragraph.strip())
                current = ""
                for sentence in sentences:
                    if len(current) + len(sentence) + 1 <= self.chunk_chars:
                        current = f"{current} {sentence}".strip()
                        continue
                    if current:
                        pieces.append({"page_number": page, "paragraph_index": para_index, "text": current, "translate": True})
                    while len(sentence) > self.chunk_chars:
                        split_at = sentence.rfind(" ", 0, self.chunk_chars + 1)
                        if split_at < self.chunk_chars // 2:
                            split_at = self.chunk_chars
                        pieces.append({"page_number": page, "paragraph_index": para_index, "text": sentence[:split_at], "translate": True})
                        sentence = sentence[split_at:].lstrip()
                    current = sentence
                if current:
                    pieces.append({"page_number": page, "paragraph_index": para_index, "text": current, "translate": True})
        return pieces

    def translate(
        self,
        text: str,
        *,
        source_language: str = "auto",
        target_language: str,
        batch_size: int | None = None,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if len(text) > self.max_chars:
            raise ValueError(f"text exceeds {self.max_chars} character limit; document was not truncated")
        if source_language not in {"auto", *LANGUAGE_CODES} or target_language not in LANGUAGE_CODES:
            raise ValueError("unsupported source or target language; supported languages are ar, fr, en (no Darija model)")
        if not text.strip():
            raise ValueError("text must not be empty")
        detection = self.language_detector.detect(text[:50_000], language_hint=source_language)
        source = detection.get("language") if source_language == "auto" else source_language
        if source not in LANGUAGE_CODES:
            raise ValueError(f"could not detect a supported source language: {source or 'unknown'}")
        if source == target_language:
            raise ValueError("source and target languages must be different")
        if (source, target_language) not in self.DIRECTIONS:
            raise ValueError(f"unsupported translation direction: {source}->{target_language}")
        size = batch_size or self.batch_size
        if not 1 <= size <= 16:
            raise ValueError("batch_size must be in 1..16")
        pieces = self._pieces(text)
        translate_indices = [i for i, item in enumerate(pieces) if item["translate"]]
        if len(translate_indices) > self.max_chunks:
            raise ValueError(f"document requires {len(translate_indices)} chunks; limit is {self.max_chunks}")
        model_id, language_codes = self._available_translation_model(
            source, target_language, model_id
        )
        try:
            for start in range(0, len(translate_indices), size):
                indices = translate_indices[start:start + size]
                outputs = self.runtime.generate_batch(
                    model_id,
                    [pieces[index]["text"] for index in indices],
                    max_input_tokens=900,
                    max_new_tokens=900,
                    source_lang_code=language_codes[source] if language_codes else None,
                    target_lang_code=language_codes[target_language] if language_codes else None,
                )
                for index, output in zip(indices, outputs):
                    pieces[index]["translated"] = output
        finally:
            self.runtime.unload()
        paragraphs: list[tuple[int | None, int, list[str]]] = []
        for piece in pieces:
            key = (piece["page_number"], piece["paragraph_index"])
            if not paragraphs or paragraphs[-1][:2] != key:
                paragraphs.append((key[0], key[1], []))
            value = piece.get("translated", piece["text"])
            if value:
                paragraphs[-1][2].append(value)
        output_parts: list[str] = []
        current_page = object()
        for page, _, values in paragraphs:
            if page != current_page:
                current_page = page
                if page is not None:
                    output_parts.append(f"--- Page {page} ---")
            output_parts.append(" ".join(values))
        translated = "\n\n".join(output_parts)
        return {"source_text": text, "translation": translated, "source_language": source, "target_language": target_language, "model_id": model_id, "method": "neural_machine_translation", "rtl": target_language == "ar", "chunk_count": len(translate_indices), "batch_size": size, "source_references": [{"page_number": item["page_number"], "paragraph_index": item["paragraph_index"]} for item in pieces if item["translate"]], "warnings": []}

    def model_info(self) -> dict[str, Any]:
        nllb = self._model_status(self.NLLB_MODEL_ID)
        m2m = self._model_status(self.MODEL_ID)
        primary = nllb if nllb["available"] else m2m
        dirs = []
        for a, b in self.DIRECTIONS:
            dirs.append({"source": a, "target": b, "available": primary["available"], "reason": primary["reason"]})
        return {"primary_model": primary, "languages": list(LANGUAGE_CODES), "directions": dirs, "language_codes": {"m2m100": LANGUAGE_CODES, "nllb-600m": self.NLLB_LANGUAGE_CODES}, "alternatives": {"nllb-600m": nllb, "m2m100-418m": m2m, "opus-mt-ar-fr": self._model_status("opus-mt-ar-fr")}, "darija_supported": False, "auto_download": False}