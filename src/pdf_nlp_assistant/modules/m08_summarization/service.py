"""CPU-first summarization with source-sentence traceability."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pdf_nlp_assistant.core.errors import ResourceUnavailableError
from pdf_nlp_assistant.modules.m05_language.detector import LanguageDetector
from pdf_nlp_assistant.runtime.seq2seq import LocalSeq2SeqRuntime


PAGE_MARKER = re.compile(r"(?m)^---\s*Page\s+(\d+)\s*---\s*$")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?؟۔])\s+|\n+")


class SummarizationService:
    LENGTHS = {"short": 0.09, "medium": 0.16, "detailed": 0.26}
    MODEL_ID = "bart-large-cnn"
    MULTILINGUAL_MODEL_ID = "mT5_multilingual_XLSum"
    LANGUAGE_CODES = {"ar": "ar", "fr": "fr", "en": "en"}

    def __init__(self, *, language_detector: LanguageDetector, runtime: LocalSeq2SeqRuntime, max_chars: int = 300_000, chunk_sentences: int = 80, max_sentences: int = 100) -> None:
        self.language_detector, self.runtime = language_detector, runtime
        self.max_chars, self.chunk_sentences, self.max_sentences = max_chars, chunk_sentences, max_sentences

    @staticmethod
    def _sections(text: str) -> list[dict[str, Any]]:
        matches = list(PAGE_MARKER.finditer(text))
        if not matches:
            return [{"page_number": None, "text": text}]
        sections = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            sections.append({"page_number": int(match.group(1)), "text": text[match.end():end].strip()})
        prefix = text[:matches[0].start()].strip()
        if prefix:
            sections.insert(0, {"page_number": None, "text": prefix})
        return sections

    @staticmethod
    def _sentences(text: str) -> list[str]:
        return [part.strip() for part in SENTENCE_BOUNDARY.split(text) if part.strip()]

    def _records(self, text: str) -> list[dict[str, Any]]:
        records = []
        global_index = 0
        for section_index, section in enumerate(self._sections(text)):
            for paragraph_index, paragraph in enumerate(section["text"].splitlines()):
                for sentence in self._sentences(paragraph):
                    records.append({"text": sentence, "page_number": section["page_number"], "section_index": section_index, "paragraph_index": paragraph_index, "sentence_index": global_index})
                    global_index += 1
        return records

    @staticmethod
    def _score_chunk(records: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
        if len(records) == 1:
            return [(records[0], 1.0)]
        vectorizer = TfidfVectorizer(max_features=30_000, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
        try:
            matrix = vectorizer.fit_transform([row["text"] for row in records])
            scores = np.asarray(matrix.sum(axis=1)).ravel()
            scores *= np.linspace(1.08, 0.92, num=len(records))
        except ValueError:
            scores = np.ones(len(records), dtype=float)
        return list(zip(records, scores.tolist()))

    def _extractive(self, records: list[dict[str, Any]], length: str, max_sentences: int | None) -> dict[str, Any]:
        if max_sentences is not None and not 1 <= max_sentences <= self.max_sentences:
            raise ValueError(f"max_sentences must be in 1..{self.max_sentences}")
        ratio = self.LENGTHS.get(length)
        if ratio is None:
            raise ValueError("length must be short, medium, or detailed")
        target = max_sentences or min(self.max_sentences, max(1, math.ceil(len(records) * ratio)))
        target = min(target, len(records))
        if max_sentences is None and len(records) <= 3:
            return {"summary": " ".join(row["text"] for row in records), "method": "extractive_tfidf_sentence_ranking", "summary_sentence_count": len(records), "source_sentence_refs": [{k: row[k] for k in ("page_number", "section_index", "paragraph_index", "sentence_index")} for row in records], "chunk_count": 1}
        chunks = [records[i:i + self.chunk_sentences] for i in range(0, len(records), self.chunk_sentences)]
        candidates: list[tuple[dict[str, Any], float]] = []
        for chunk in chunks:
            scored = self._score_chunk(chunk)
            count = min(len(scored), max(2, math.ceil(target * len(chunk) / len(records) * 1.7)))
            candidates.extend(sorted(scored, key=lambda item: item[1], reverse=True)[:count])
        candidates.sort(key=lambda item: item[1], reverse=True)
        selected: list[dict[str, Any]] = []
        selected_indices: list[int] = []
        texts = [row[0]["text"] for row in candidates]
        try:
            global_vectorizer = TfidfVectorizer(max_features=30_000, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
            matrix = global_vectorizer.fit_transform(texts)
            # Greedy salience selection with cosine redundancy suppression.
            candidate_order = np.argsort([-score for _, score in candidates]).tolist()
            for idx in candidate_order:
                if len(selected) >= target:
                    break
                if selected_indices and cosine_similarity(matrix[idx], matrix[selected_indices]).max() > 0.84:
                    continue
                selected.append(candidates[idx][0])
                selected_indices.append(idx)
        except ValueError:
            selected = [item[0] for item in candidates[:target]]
        if len(selected) < target:
            seen = {item["sentence_index"] for item in selected}
            for record, _ in candidates:
                if record["sentence_index"] not in seen:
                    selected.append(record); seen.add(record["sentence_index"])
                    if len(selected) >= target: break
        selected.sort(key=lambda item: item["sentence_index"])
        summary = " ".join(item["text"] for item in selected)
        return {"summary": summary, "method": "extractive_tfidf_sentence_ranking", "summary_sentence_count": len(selected), "source_sentence_refs": [{k: item[k] for k in ("page_number", "section_index", "paragraph_index", "sentence_index")} for item in selected], "chunk_count": len(chunks)}

    def summarize(
        self,
        text: str,
        *,
        language: str = "auto",
        length: str = "medium",
        max_sentences: int | None = None,
        method: str = "extractive",
        abstractive_model_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if len(text) > self.max_chars:
            raise ValueError(f"text exceeds {self.max_chars} character limit; document was not truncated")
        if method not in {"extractive", "abstractive"}:
            raise ValueError("method must be extractive or abstractive")
        if length not in self.LENGTHS:
            raise ValueError("length must be short, medium, or detailed")
        if not text.strip():
            return {"summary": "", "language": language if language != "auto" else "unknown", "method": "extractive_tfidf_sentence_ranking", "source_sentence_count": 0, "summary_sentence_count": 0, "source_sentence_refs": [], "chunk_count": 0, "warnings": ["EMPTY_TEXT"]}
        detection = self.language_detector.detect(text[:50_000], language_hint=language)
        detected_language = detection.get("language") or "unknown"
        records = self._records(text)
        if not records:
            return {"summary": "", "language": detected_language, "method": "extractive_tfidf_sentence_ranking", "source_sentence_count": 0, "summary_sentence_count": 0, "source_sentence_refs": [], "chunk_count": 0, "warnings": ["NO_SENTENCES"]}
        if method == "abstractive":
            model_id = abstractive_model_id or self.MODEL_ID
            if model_id not in {self.MODEL_ID, self.MULTILINGUAL_MODEL_ID}:
                raise ValueError(f"unsupported abstractive model: {model_id}")
            status = self.runtime.availability(model_id)
            if (
                status.get("reason") == "RESOURCE_HEAVY_SLOT_BUSY"
                and getattr(self.runtime, "loaded_id", None) not in {None, model_id}
            ):
                self.runtime.unload()
                status = self.runtime.availability(model_id)
            registry = getattr(self.runtime, "registry", None)
            record = registry.maybe_get(model_id) if registry is not None else None
            license_verified = record is None or record.license_status == "VERIFIED"
            language_supported = (
                detected_language == "en"
                if model_id == self.MODEL_ID
                else detected_language in self.LANGUAGE_CODES
            )
            if not language_supported or not status.get("available") or not license_verified:
                reason = (
                    "MODEL_UNAVAILABLE: bart-large-cnn is English-only"
                    if model_id == self.MODEL_ID and not language_supported
                    else f"MODEL_UNAVAILABLE: {model_id} does not support {detected_language}"
                    if not language_supported
                    else str(status.get("reason") or "MODEL_UNAVAILABLE")
                )
                if record is not None and not license_verified:
                    reason = f"LICENSE_{record.license_status}: {model_id} checkpoint is not approved"
                raise ResourceUnavailableError(
                    reason,
                    details={
                        "reason": "MODEL_UNAVAILABLE" if license_verified else "LICENSE_BLOCKED",
                        "model_id": model_id,
                    },
                )
            chunks: list[str] = []
            current = ""
            max_chunk_chars = 1000 if model_id == self.MULTILINGUAL_MODEL_ID else 1800
            for row in records:
                sentence = row["text"]
                if current and len(current) + len(sentence) + 1 > max_chunk_chars:
                    chunks.append(current); current = ""
                current = f"{current} {sentence}".strip()
            if current: chunks.append(current)
            max_new = (
                min(128, max_sentences * 16)
                if max_sentences
                else {"short": 48, "medium": 84, "detailed": 128}[length]
                if model_id == self.MULTILINGUAL_MODEL_ID
                else min(512, max_sentences * 32)
                if max_sentences
                else {"short": 64, "medium": 128, "detailed": 256}[length]
            )
            outputs = []
            try:
                for start in range(0, len(chunks), 4):
                    outputs.extend(self.runtime.generate_batch(
                        model_id,
                        chunks[start:start + 4],
                        max_input_tokens=512 if model_id == self.MULTILINGUAL_MODEL_ID else 900,
                        max_new_tokens=max_new,
                    ))
            finally:
                self.runtime.unload()
            result = {"summary": "\n\n".join(output for output in outputs if output), "method": f"abstractive:{model_id}", "model_id": model_id, "summary_sentence_count": sum(len(self._sentences(output)) for output in outputs), "source_sentence_refs": [], "chunk_count": len(chunks), "warnings": ["SOURCE_SENTENCE_ALIGNMENT_UNAVAILABLE_ABSTRACTIVE"]}
        else:
            result = self._extractive(records, length, max_sentences)
        result.update({"language": detected_language, "source_sentence_count": len(records), "warnings": result.get("warnings", []), "model_id": None if method == "extractive" else result.get("model_id"), "language_detection": {"confidence_available": detection.get("confidence_available", False), "confidence": detection.get("confidence")}})
        return result

    def model_info(self) -> dict[str, Any]:
        bart = self.runtime.availability(self.MODEL_ID)
        multilingual = self.runtime.availability(self.MULTILINGUAL_MODEL_ID)
        registry = getattr(self.runtime, "registry", None)
        record = registry.maybe_get(self.MULTILINGUAL_MODEL_ID) if registry is not None else None
        if record is not None and record.license_status != "VERIFIED":
            multilingual = {
                **multilingual,
                "available": False,
                "reason": f"LICENSE_{record.license_status}: mT5 XLSum checkpoint licensing is unresolved",
            }
        return {"production_method": "extractive TF-IDF sentence ranking (CPU)", "abstractive_model": bart, "abstractive_models": {"bart-large-cnn": bart, "mT5_multilingual_XLSum": multilingual}, "french_quality_validated": False, "auto_download": False}
