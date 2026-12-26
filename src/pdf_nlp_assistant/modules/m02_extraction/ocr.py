"""M02 - real Tesseract 5 OCR integration.

The Python wrapper is not enough: the ``tesseract`` executable, its version,
``tessdata`` directory and installed language packs are detected separately.
When anything is missing the engine raises a structured error and never
fabricates text. OCR only runs on explicitly selected pages, or on pages that
native extraction flagged as needing OCR.

Tesseract word confidences are reported as *engine confidence*, never as WER
or CER. No accuracy metric is invented.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import importlib.util
import importlib.metadata
from typing import Any, Callable, Iterable, Protocol

import pdfplumber
from pydantic import BaseModel, ConfigDict, Field

from pdf_nlp_assistant.core.errors import (
    OCRLanguageMissingError,
    OCRUnavailableError,
    PageLimitExceededError,
    PDFExtractionError,
    ProcessingTimeoutError,
)
from pdf_nlp_assistant.core.logging_config import get_logger
from pdf_nlp_assistant.core.settings import AppSettings
from pdf_nlp_assistant.storage.files import DocumentRecord, DocumentStore

from .preprocess import PreprocessOptions, preprocess_image
from .rtl import analyze_text, script_profile

logger = get_logger("m02_ocr")

WINDOWS_INSTALL_HINT = (
    "Installez Tesseract 5 pour Windows (UB Mannheim): "
    "https://github.com/UB-Mannheim/tesseract/wiki . Ajoutez le dossier "
    "d'installation (ex. C:\\Program Files\\Tesseract-OCR) au PATH, puis verifiez "
    "`tesseract --version` et `tesseract --list-langs`. Installez les packs "
    "ara, fra et eng via l'installeur ou en copiant les fichiers .traineddata "
    "dans le dossier tessdata."
)

LANGUAGE_ALIASES = {
    "ar": "ara",
    "ara": "ara",
    "arabic": "ara",
    "arabe": "ara",
    "fr": "fra",
    "fra": "fra",
    "french": "fra",
    "francais": "fra",
    "français": "fra",
    "en": "eng",
    "eng": "eng",
    "english": "eng",
    "anglais": "eng",
}
SUPPORTED_LANGUAGES = ("ara", "fra", "eng")
_TESSDATA_ENV_LOCK = threading.RLock()


class TesseractStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    available: bool
    executable: str | None = None
    version: str | None = None
    tessdata_dir: str | None = None
    languages: list[str] = Field(default_factory=list)
    missing_supported: list[str] = Field(default_factory=list)
    message: str
    install_hint: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PaddleOcrStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    available: bool
    package_version: str | None = None
    paddle_version: str | None = None
    languages: list[str] = Field(default_factory=list)
    message: str

    def to_public_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class OcrWord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    bbox: list[float]
    confidence: float | None = None
    level: int = 5
    line: int = 0


class OcrPageResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    page_number: int
    status: str
    engine: str = "tesseract"
    engine_version: str | None = None
    languages: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    text: str = ""
    text_normalized: str = ""
    text_display: str = ""
    rtl: dict[str, Any] = Field(default_factory=dict)
    words: list[OcrWord] = Field(default_factory=list)
    engine_confidence_mean: float | None = None
    char_count: int = 0
    word_count: int = 0
    duration_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "status": self.status,
            "languages": self.languages,
            "char_count": self.char_count,
            "word_count": self.word_count,
            "engine_confidence_mean": self.engine_confidence_mean,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "warnings": list(self.warnings),
        }


class OcrRunOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = ""
    words: list[OcrWord] = Field(default_factory=list)
    engine_confidence_mean: float | None = None


class OcrRunner(Protocol):
    def run(
        self,
        image: Any,
        *,
        languages: list[str],
        psm: int,
        timeout: float,
    ) -> OcrRunOutput: ...


class TesseractRunner:
    """Real pytesseract runner, with a CLI fallback for text-only output."""

    def __init__(
        self, executable: str | None = None, tessdata_dir: str | None = None
    ) -> None:
        self.executable = executable
        self.tessdata_dir = tessdata_dir

    def run(
        self,
        image: Any,
        *,
        languages: list[str],
        psm: int,
        timeout: float,
    ) -> OcrRunOutput:
        lang = "+".join(languages)
        try:
            import pytesseract
            from pytesseract import Output
        except Exception as exc:  # noqa: BLE001 - optional import
            return self._run_cli(
                image, languages=languages, psm=psm, timeout=timeout, cause=exc
            )

        if self.executable:
            pytesseract.pytesseract.tesseract_cmd = self.executable
        config = f"--oem 3 --psm {psm}"
        # pytesseract splits config differently on Windows and can pass the
        # quotes as literal path characters. Use TESSDATA_PREFIX for the
        # duration of the call so paths containing spaces remain valid.
        try:
            with _TESSDATA_ENV_LOCK:
                previous_tessdata = os.environ.get("TESSDATA_PREFIX")
                if self.tessdata_dir:
                    os.environ["TESSDATA_PREFIX"] = self.tessdata_dir
                try:
                    data = pytesseract.image_to_data(
                        image,
                        lang=lang,
                        config=config,
                        output_type=Output.DICT,
                        timeout=timeout,
                    )
                finally:
                    if self.tessdata_dir:
                        if previous_tessdata is None:
                            os.environ.pop("TESSDATA_PREFIX", None)
                        else:
                            os.environ["TESSDATA_PREFIX"] = previous_tessdata
        except RuntimeError as exc:
            if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                raise ProcessingTimeoutError(
                    f"OCR Tesseract depasse le delai de {timeout:.0f}s.",
                    details={"timeout_seconds": timeout},
                ) from exc
            raise
        except Exception as exc:  # noqa: BLE001 - pytesseract errors vary
            message = str(exc)
            if "tesseract is not installed" in message.lower() or "not found" in message.lower():
                raise OCRUnavailableError(
                    "Tesseract introuvable au moment de l'OCR.",
                    details={"install_hint": WINDOWS_INSTALL_HINT},
                ) from exc
            raise

        words: list[OcrWord] = []
        lines: dict[tuple[int, int, int], list[str]] = {}
        confidences: list[float] = []
        for index, raw_text in enumerate(data.get("text", [])):
            text = str(raw_text or "").strip()
            level = int(data.get("level", [0] * len(data.get("text", [])))[index])
            if level != 5 or not text:
                continue
            try:
                confidence = float(data["conf"][index])
            except (KeyError, TypeError, ValueError):
                confidence = None
            if confidence is not None and confidence >= 0:
                confidences.append(confidence)
            block = int(data.get("block_num", [0] * len(data["text"]))[index])
            paragraph = int(data.get("par_num", [0] * len(data["text"]))[index])
            line = int(data.get("line_num", [0] * len(data["text"]))[index])
            words.append(
                OcrWord(
                    text=text,
                    bbox=[
                        float(data["left"][index]),
                        float(data["top"][index]),
                        float(data["width"][index]),
                        float(data["height"][index]),
                    ],
                    confidence=confidence,
                    level=level,
                    line=line,
                )
            )
            lines.setdefault((block, paragraph, line), []).append(text)

        text_lines = [" ".join(items) for items in lines.values()]
        mean = round(sum(confidences) / len(confidences), 2) if confidences else None
        return OcrRunOutput(
            text="\n".join(text_lines), words=words, engine_confidence_mean=mean
        )

    def _run_cli(
        self,
        image: Any,
        *,
        languages: list[str],
        psm: int,
        timeout: float,
        cause: Exception,
    ) -> OcrRunOutput:
        executable = self.executable or shutil.which("tesseract")
        if not executable:
            raise OCRUnavailableError(
                "pytesseract indisponible et executable tesseract introuvable.",
                details={"install_hint": WINDOWS_INSTALL_HINT, "cause": str(cause)},
            )
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        try:
            completed = subprocess.run(
                [
                    executable,
                    "stdin",
                    "stdout",
                    "-l",
                    "+".join(languages),
                    "--oem",
                    "3",
                    "--psm",
                    str(psm),
                    *(
                        ["--tessdata-dir", self.tessdata_dir]
                        if self.tessdata_dir
                        else []
                    ),
                ],
                input=buffer.getvalue(),
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProcessingTimeoutError(
                f"OCR Tesseract depasse le delai de {timeout:.0f}s.",
                details={"timeout_seconds": timeout},
            ) from exc
        if completed.returncode != 0:
            raise PDFExtractionError(
                "Echec du moteur OCR Tesseract via CLI.",
                details={
                    "returncode": completed.returncode,
                    "stderr": completed.stderr.decode("utf-8", errors="replace")[:500],
                },
            )
        text = completed.stdout.decode("utf-8", errors="replace")
        return OcrRunOutput(text=text, words=[], engine_confidence_mean=None)


class PaddleOcrRunner:
    def __init__(self) -> None:
        self._engines: dict[str, Any] = {}

    def _engine(self, lang: str):
        if lang not in self._engines:
            from paddleocr import PaddleOCR
            paddle_lang = {"eng": "en", "fra": "fr", "ara": "ar"}.get(lang, "en")
            self._engines[lang] = PaddleOCR(
                lang=paddle_lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return self._engines[lang]

    def run(
        self,
        image: Any,
        *,
        languages: list[str],
        psm: int,
        timeout: float,
    ) -> OcrRunOutput:
        import numpy as np
        engine_lang = next((lang for lang in languages if lang in {"eng", "fra", "ara"}), "eng")
        if hasattr(image, "convert"):
            image = image.convert("RGB")
        result = self._engine(engine_lang).predict(np.asarray(image))
        texts: list[str] = []
        words: list[OcrWord] = []
        scores: list[float] = []
        for page in result or []:
            for text, score, box in zip(
                page.get("rec_texts", []),
                page.get("rec_scores", []),
                page.get("rec_boxes", []),
            ):
                value = str(text).strip()
                if not value:
                    continue
                texts.append(value)
                score_value = float(score)
                scores.append(score_value)
                if hasattr(box, "tolist"):
                    box = box.tolist()
                if isinstance(box, (list, tuple)) and len(box) >= 4:
                    x1, y1, x2, y2 = map(float, box[:4])
                    words.append(
                        OcrWord(
                            text=value,
                            bbox=[x1, y1, x2, y2],
                            confidence=round(score_value * 100.0, 2),
                            level=5,
                            line=len(texts),
                        )
                    )
        return OcrRunOutput(
            text="\n".join(texts),
            words=words,
            engine_confidence_mean=(
                round(sum(scores) / len(scores) * 100.0, 2)
                if scores
                else None
            ),
        )


def detect_paddleocr() -> PaddleOcrStatus:
    package = importlib.util.find_spec("paddleocr") is not None
    paddle = importlib.util.find_spec("paddle") is not None
    available = package and paddle
    package_version = None
    paddle_version = None
    if package:
        try:
            package_version = importlib.metadata.version("paddleocr")
        except importlib.metadata.PackageNotFoundError:
            package_version = None
    if paddle:
        try:
            paddle_version = importlib.metadata.version("paddlepaddle")
        except importlib.metadata.PackageNotFoundError:
            paddle_version = None
    if available:
        message = "PaddleOCR detecte avec PaddlePaddle CPU."
        languages = ["eng", "fra", "ara"]
    else:
        message = "PaddleOCR ou PaddlePaddle absent."
        languages = []
    return PaddleOcrStatus(
        available=bool(available),
        package_version=package_version,
        paddle_version=paddle_version,
        languages=languages,
        message=message,
    )


def normalize_languages(languages: Iterable[str] | None) -> list[str]:
    normalized: list[str] = []
    for raw in languages or []:
        for part in str(raw).replace("+", ",").replace(" ", ",").split(","):
            key = part.strip().lower()
            if not key:
                continue
            code = LANGUAGE_ALIASES.get(key, key)
            if code not in normalized:
                normalized.append(code)
    return normalized


def detect_tesseract(
    *, executable: str | None = None, tessdata_dir: str | None = None
) -> TesseractStatus:
    """Detect the real Tesseract executable, version, tessdata and languages.

    A configured executable that does not exist falls back to ``PATH``.
    """

    path = (shutil.which(executable) if executable else None) or shutil.which("tesseract")
    if not path:
        return TesseractStatus(
            available=False,
            languages=[],
            missing_supported=list(SUPPORTED_LANGUAGES),
            message=(
                "Tesseract introuvable (chemin configure et PATH). L'OCR est indisponible; "
                "aucun texte ne sera invente."
            ),
            install_hint=WINDOWS_INSTALL_HINT,
        )

    version: str | None = None
    try:
        completed = subprocess.run(
            [path, "--version"], capture_output=True, text=True, timeout=10, check=False
        )
        output = (completed.stdout or completed.stderr or "").strip()
        version = output.splitlines()[0].strip() if output else None
    except (OSError, subprocess.SubprocessError):
        return TesseractStatus(
            available=False,
            languages=[],
            missing_supported=list(SUPPORTED_LANGUAGES),
            message=f"Tesseract ne demarre pas: {path}. L'OCR est indisponible.",
            install_hint=WINDOWS_INSTALL_HINT,
        )

    languages: list[str] = []
    lang_command = [path]
    if tessdata_dir:
        lang_command.extend(["--tessdata-dir", tessdata_dir])
    lang_command.append("--list-langs")
    try:
        completed = subprocess.run(
            lang_command,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        output = (completed.stdout or "") + "\n" + (completed.stderr or "")
        for line in output.splitlines():
            candidate = line.strip()
            if not candidate or "list of available" in candidate.lower():
                continue
            if candidate.startswith("Error") or ":" in candidate:
                continue
            languages.append(candidate)
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - platform defence
        languages = []
    languages = sorted({language for language in languages if language})

    detected_tessdata_dir = None
    if not tessdata_dir:
        try:
            completed = subprocess.run(
                [path, "--print-tessdata-dir"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if completed.returncode == 0:
                detected_tessdata_dir = (completed.stdout or "").strip() or None
        except (OSError, subprocess.SubprocessError):  # pragma: no cover
            detected_tessdata_dir = None
    if not tessdata_dir:
        tessdata_dir = detected_tessdata_dir or os.environ.get("TESSDATA_PREFIX")

    missing = [language for language in SUPPORTED_LANGUAGES if language not in languages]
    message = (
        f"Tesseract detecte ({version or 'version inconnue'}), "
        f"langues: {', '.join(languages) or 'aucune'}."
    )
    if missing:
        message += " Packs manquants: " + ", ".join(missing) + "."
    return TesseractStatus(
        available=True,
        executable=path,
        version=version,
        tessdata_dir=tessdata_dir,
        languages=languages,
        missing_supported=missing,
        message=message,
        install_hint=WINDOWS_INSTALL_HINT if missing else None,
    )


def _check_pages(page_count: int, pages: Iterable[int]) -> list[int]:
    selected: list[int] = []
    for value in pages:
        number = int(value)
        if number < 1 or number > page_count:
            raise PDFExtractionError(
                f"Page {number} hors limites (1..{page_count}).",
                details={"page": number, "page_count": page_count},
            )
        if number not in selected:
            selected.append(number)
    return selected


class OcrEngine:
    """Detect OCR engines and OCR selected pages with explicit failure modes."""

    def __init__(
        self,
        settings: AppSettings,
        store: DocumentStore,
        *,
        status_provider: Callable[[], TesseractStatus] | None = None,
        runner: OcrRunner | None = None,
        engine_name: str = "tesseract",
    ) -> None:
        self.settings = settings
        self.store = store
        self.engine_name = engine_name
        self._status_provider = status_provider or (
            lambda: detect_tesseract(
                executable=settings.pdf.tesseract_executable,
                tessdata_dir=settings.pdf.tessdata_dir,
            )
        )
        self._status_cache: TesseractStatus | PaddleOcrStatus | None = None
        self.runner: OcrRunner = runner or TesseractRunner(
            settings.pdf.tesseract_executable, settings.pdf.tessdata_dir
        )

    # -- detection ----------------------------------------------------
    def status(self, *, refresh: bool = False) -> TesseractStatus | PaddleOcrStatus:
        if self._status_cache is None or refresh:
            self._status_cache = (
                detect_paddleocr()
                if self.engine_name == "paddleocr"
                else self._status_provider()
            )
        return self._status_cache

    def ensure(
        self,
        languages: Iterable[str] | None = None,
        *,
        engine_name: str | None = None,
    ) -> list[str]:
        effective_engine = engine_name or self.engine_name
        requested = normalize_languages(languages) or ["fra"]
        status = detect_paddleocr() if effective_engine == "paddleocr" else self.status()
        if effective_engine == "paddleocr":
            if not isinstance(status, PaddleOcrStatus) or not status.available:
                raise OCRUnavailableError(
                    status.message,
                    details={"engine": "paddleocr", "required_languages": requested},
                )
            missing = [language for language in requested if language not in status.languages]
            if missing:
                raise OCRLanguageMissingError(
                    "Packs de langue PaddleOCR non verifies: " + ", ".join(missing),
                    details={"missing_languages": missing, "installed_languages": status.languages},
                )
            return requested
        if not status.available:
            raise OCRUnavailableError(
                status.message,
                details={
                    "install_hint": status.install_hint or WINDOWS_INSTALL_HINT,
                    "executable": status.executable,
                    "required_languages": requested,
                },
            )
        missing = [language for language in requested if language not in status.languages]
        if missing:
            raise OCRLanguageMissingError(
                "Packs de langue Tesseract manquants: "
                + ", ".join(missing)
                + f". Installes: {', '.join(status.languages) or 'aucun'}.",
                details={
                    "missing_languages": missing,
                    "installed_languages": status.languages,
                    "requested_languages": requested,
                    "install_hint": WINDOWS_INSTALL_HINT,
                    "tessdata_dir": status.tessdata_dir,
                },
            )
        return requested

    # -- selection ----------------------------------------------------
    def resolve_languages(
        self,
        record: DocumentRecord,
        *,
        pages: Iterable[int] | None,
        requested: Iterable[str] | None,
        auto: bool,
        engine_name: str | None = None,
    ) -> list[str]:
        normalized = normalize_languages(requested)
        if not auto:
            return self.ensure(normalized or ["fra"], engine_name=engine_name)

        extraction = self.store.read_artifact(record.id, "extraction")
        if extraction is None:
            raise PDFExtractionError(
                "Selection automatique impossible: executez d'abord l'extraction native.",
                details={"document_id": record.id},
            )
        page_filter = set(pages or [])
        texts: list[str] = []
        for page in extraction.get("pages", []):
            if page_filter and int(page.get("page_number", 0)) not in page_filter:
                continue
            texts.append(str(page.get("text", "")))
        profile = script_profile("\n".join(texts))
        if profile["arabic_chars"] > 0 and profile["arabic_chars"] >= profile["latin_chars"]:
            selected = ["ara"]
        elif profile["latin_chars"] > 0:
            joined = "\n".join(texts)
            selected = ["fra"] if any(char in joined for char in "àâçéèêëîïôûùüÿœ") else ["eng"]
        else:
            raise OCRLanguageMissingError(
                "Selection automatique impossible: aucune couche texte fiable "
                "sur les pages demandees. Precisez les langues explicitement.",
                details={
                    "reason": "AUTO_LANGUAGE_UNDETERMINED",
                    "pages": sorted(page_filter) if page_filter else "all",
                },
            )
        logger.info("Langues OCR auto: %s (profil=%s)", selected, profile)
        return self.ensure(selected, engine_name=engine_name)

    def pages_to_ocr(
        self, record: DocumentRecord, pages: Iterable[int] | None
    ) -> list[int]:
        if pages is not None:
            selected = _check_pages(record.page_count, pages)
            if not selected:
                raise PDFExtractionError("Aucune page selectionnee pour l'OCR.")
            if len(selected) > self.settings.pdf.max_ocr_pages_per_run:
                raise PageLimitExceededError(
                    f"Trop de pages OCR: {len(selected)} > "
                    f"{self.settings.pdf.max_ocr_pages_per_run}.",
                    details={
                        "pages": len(selected),
                        "max_ocr_pages_per_run": self.settings.pdf.max_ocr_pages_per_run,
                    },
                )
            return selected
        extraction = self.store.read_artifact(record.id, "extraction")
        if extraction is None:
            raise PDFExtractionError(
                "Executez d'abord POST /documents/{id}/extract avant l'OCR.",
                details={"document_id": record.id},
            )
        selected = [
            int(number)
            for number in extraction.get("summary", {}).get("pages_needing_ocr", [])
        ]
        if len(selected) > self.settings.pdf.max_ocr_pages_per_run:
            raise PageLimitExceededError(
                f"Trop de pages OCR: {len(selected)} > "
                f"{self.settings.pdf.max_ocr_pages_per_run}.",
                details={
                    "pages": len(selected),
                    "max_ocr_pages_per_run": self.settings.pdf.max_ocr_pages_per_run,
                },
            )
        return selected

    # -- execution ----------------------------------------------------
    def ocr_pages(
        self,
        record: DocumentRecord,
        *,
        pages: Iterable[int] | None = None,
        languages: Iterable[str] | None = None,
        dpi: int | None = None,
        preprocessing: PreprocessOptions | None = None,
        psm: int = 3,
        auto_languages: bool = False,
        timeout_seconds: float | None = None,
        cancel_event: Any | None = None,
        engine: str | None = None,
    ) -> dict[str, Any]:
        effective_engine = engine or self.engine_name
        active_runner = PaddleOcrRunner() if effective_engine == "paddleocr" else self.runner
        selected = self.pages_to_ocr(record, pages)
        if not selected:
            return {
                "schema_version": "1.0",
                "document_id": record.id,
                "engine": effective_engine,
                "languages": [],
                "pages": [],
                "summary": {
                    "pages_requested": 0,
                    "pages_processed": 0,
                    "pages_failed": 0,
                    "pages_skipped": 0,
                    "total_characters": 0,
                },
                "warnings": ["NO_PAGES_NEED_OCR: aucune page sans couche texte detectee."],
            }
        resolved_languages = self.resolve_languages(
            record,
            pages=selected,
            requested=languages,
            auto=auto_languages,
            engine_name=effective_engine,
        )
        status = (
            detect_paddleocr()
            if effective_engine == "paddleocr"
            else self.status(refresh=True)
        )
        requested_dpi = int(dpi or self.settings.pdf.default_ocr_dpi)
        effective_dpi = max(
            72, min(requested_dpi, self.settings.pdf.max_ocr_dpi)
        )
        warnings: list[str] = []
        if effective_dpi != requested_dpi:
            warnings.append(
                f"DPI_CLAMPED: {requested_dpi} -> {effective_dpi} (max "
                f"{self.settings.pdf.max_ocr_dpi})."
            )
        timeout = float(timeout_seconds or self.settings.pdf.ocr_timeout_seconds)
        options = preprocessing or PreprocessOptions()

        path = self.store.document_path(record.id)
        try:
            pdf = pdfplumber.open(str(path))
        except Exception as exc:  # noqa: BLE001
            raise PDFExtractionError(
                f"Ouverture du PDF pour OCR impossible: {type(exc).__name__}: {exc}",
                details={"document_id": record.id},
            ) from exc

        results: list[OcrPageResult] = []
        try:
            page_count = len(pdf.pages)
            for page_number in _check_pages(page_count, selected):
                if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
                    warnings.append(f"OCR_CANCELLED_AFTER_PAGE: {page_number - 1}")
                    break
                page = pdf.pages[page_number - 1]
                started = time.perf_counter()
                try:
                    render_dpi = effective_dpi
                    image = page.to_image(
                        resolution=render_dpi, antialias=True
                    ).original
                    width, height = image.size
                    pixels = width * height
                    if pixels > self.settings.pdf.max_image_pixels:
                        scale = (
                            self.settings.pdf.max_image_pixels / max(1, pixels)
                        ) ** 0.5
                        render_dpi = max(72, int(render_dpi * scale))
                        warnings_page = [
                            f"IMAGE_PIXEL_BOUND: {pixels} -> limite "
                            f"{self.settings.pdf.max_image_pixels}, DPI {render_dpi}."
                        ]
                        image = page.to_image(
                            resolution=render_dpi, antialias=True
                        ).original
                    else:
                        warnings_page = []
                    processed = preprocess_image(
                        image,
                        options,
                        max_pixels=self.settings.pdf.max_image_pixels,
                    )
                    warnings_page.extend(processed.warnings)
                    output = active_runner.run(
                        processed.image,
                        languages=resolved_languages,
                        psm=psm,
                        timeout=timeout,
                    )
                    variants = analyze_text(output.text)
                    duration = round((time.perf_counter() - started) * 1000.0, 2)
                    words = output.words[: self.settings.pdf.max_words_per_page]
                    if len(output.words) > len(words):
                        warnings_page.append(
                            f"OCR_WORDS_TRUNCATED: {len(output.words)} -> {len(words)}."
                        )
                    results.append(
                        OcrPageResult(
                            document_id=record.id,
                            page_number=page_number,
                            status="SUCCESS" if output.text.strip() else "EMPTY",
                            engine_version=(
                                getattr(status, "version", None)
                                if effective_engine == "tesseract"
                                else getattr(status, "package_version", None)
                            ),
                            languages=resolved_languages,
                            parameters={
                                "dpi": render_dpi,
                                "psm": psm,
                                "timeout_seconds": timeout,
                                "preprocessing": {
                                    **options.model_dump(mode="json"),
                                    **processed.metadata(),
                                },
                            },
                            text=output.text,
                            text_normalized=variants["normalized_text"],
                            text_display=variants["display_text"],
                            rtl=variants["rtl"],
                            words=words,
                            engine_confidence_mean=output.engine_confidence_mean,
                            char_count=len(output.text.strip()),
                            word_count=len(output.text.split()),
                            duration_ms=duration,
                            warnings=warnings_page,
                        )
                    )
                except ProcessingTimeoutError as exc:
                    results.append(
                        OcrPageResult(
                            document_id=record.id,
                            page_number=page_number,
                            status="FAILED",
                            languages=resolved_languages,
                            parameters={"dpi": render_dpi, "psm": psm, "timeout_seconds": timeout},
                            error=f"OCR_TIMEOUT: {exc.message}",
                            warnings=[f"OCR_TIMEOUT: {exc.message}"],
                            duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - page isolation boundary
                    logger.exception("OCR page %s en echec", page_number)
                    results.append(
                        OcrPageResult(
                            document_id=record.id,
                            page_number=page_number,
                            status="FAILED",
                            languages=resolved_languages,
                            parameters={"dpi": render_dpi, "psm": psm, "timeout_seconds": timeout},
                            error=f"OCR_FAILED: {type(exc).__name__}: {exc}",
                            warnings=[f"OCR_FAILED: {type(exc).__name__}: {exc}"],
                            duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        )
                    )
                finally:
                    try:
                        page.flush_cache()
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            pdf.close()

        successful = [result for result in results if result.status == "SUCCESS"]
        failed = [result for result in results if result.status == "FAILED"]
        confidences = [
            result.engine_confidence_mean
            for result in successful
            if result.engine_confidence_mean is not None
        ]
        if failed:
            warnings.append(
                "OCR_PARTIAL: pages en echec "
                + ", ".join(str(result.page_number) for result in failed)
                + "; les pages reussies sont conservees."
            )
        return {
            "schema_version": "1.0",
            "document_id": record.id,
            "engine": effective_engine,
            "engine_version": (
                getattr(status, "version", None)
                if effective_engine == "tesseract"
                else getattr(status, "package_version", None)
            ),
            "languages": resolved_languages,
            "parameters": {
                "dpi": effective_dpi,
                "psm": psm,
                "timeout_seconds": timeout,
                "preprocessing": options.model_dump(mode="json"),
            },
            "summary": {
                "pages_requested": len(selected),
                "pages_processed": len(results),
                "pages_failed": len(failed),
                "pages_skipped": max(0, len(selected) - len(results)),
                "total_characters": sum(result.char_count for result in successful),
                "engine_confidence_mean": (
                    round(sum(confidences) / len(confidences), 2)
                    if confidences
                    else None
                ),
                "confidence_note": (
                    "Confiance interne Tesseract (moyenne des mots). "
                    "Ce n'est ni un WER ni un CER."
                    if effective_engine == "tesseract"
                    else "Confiance interne PaddleOCR (moyenne des textes). "
                    "Ce n'est ni un WER ni un CER."
                ),
            },
            "pages": [result.model_dump(mode="json") for result in results],
            "warnings": warnings,
        }

    def run(
        self,
        record: DocumentRecord,
        **kwargs: Any,
    ) -> dict[str, Any]:
        artifact = self.ocr_pages(record, **kwargs)
        self.store.write_artifact(
            record.id,
            "ocr",
            artifact,
            metadata={
                "engine": artifact.get("engine"),
                "languages": artifact.get("languages"),
                "pages": artifact.get("summary", {}).get("pages_processed", 0),
            },
        )
        return artifact

    # -- integration --------------------------------------------------
    def integrate(
        self,
        record: DocumentRecord,
        *,
        ocr: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Merge OCR text into the extraction artefact, preserving native text."""

        extraction = self.store.read_artifact(record.id, "extraction")
        if extraction is None:
            raise PDFExtractionError(
                "Extraction native requise avant l'integration OCR.",
                details={"document_id": record.id},
            )
        ocr_artifact = ocr or self.store.read_artifact(record.id, "ocr")
        if ocr_artifact is None:
            raise PDFExtractionError(
                "Artefact OCR requis avant l'integration.",
                details={"document_id": record.id},
            )
        ocr_by_page = {
            int(page["page_number"]): page
            for page in ocr_artifact.get("pages", [])
            if page.get("status") == "SUCCESS"
        }
        integrated = 0
        for page in extraction.get("pages", []):
            number = int(page.get("page_number", 0))
            ocr_page = ocr_by_page.get(number)
            if not ocr_page:
                continue
            page.setdefault("native_text", page.get("text", ""))
            page["text"] = ocr_page.get("text", "")
            page["text_normalized"] = ocr_page.get("text_normalized", "")
            page["text_display"] = ocr_page.get("text_display", "")
            page["rtl"] = ocr_page.get("rtl", page.get("rtl", {}))
            page["extraction_method"] = "ocr"
            page["char_count"] = ocr_page.get("char_count", len(page["text"]))
            page["word_count"] = ocr_page.get("word_count", len(page["text"].split()))
            page["ocr"] = {
                "engine": ocr_artifact.get("engine"),
                "languages": ocr_page.get("languages"),
                "engine_confidence_mean": ocr_page.get("engine_confidence_mean"),
                "parameters": ocr_page.get("parameters"),
                "duration_ms": ocr_page.get("duration_ms"),
            }
            page.setdefault("quality", {})
            page["quality"]["label"] = "OCR_TEXT"
            page["quality"]["needs_ocr"] = False
            page["quality"]["reasons"] = ["OCR_TEXT_INTEGRATED"]
            integrated += 1
        extraction["ocr_integration"] = {
            "pages_integrated": integrated,
            "ocr_pages": len(ocr_artifact.get("pages", [])),
            "native_text_preserved": True,
        }
        if integrated:
            extraction["summary"]["pages_needing_ocr"] = [
                number
                for number in extraction["summary"].get("pages_needing_ocr", [])
                if number not in ocr_by_page
            ]
        self.store.write_artifact(
            record.id,
            "extraction",
            extraction,
            metadata={
                "page_count": extraction.get("page_count"),
                "document_type": extraction.get("document_type", {}).get("type"),
                "ocr_integrated": integrated,
            },
        )
        return extraction


def build_ocr_engine(settings: AppSettings, store: DocumentStore, **kwargs: Any) -> OcrEngine:
    return OcrEngine(settings, store, **kwargs)


__all__ = [
    "OcrEngine",
    "OcrPageResult",
    "TesseractRunner",
    "TesseractStatus",
    "WINDOWS_INSTALL_HINT",
    "build_ocr_engine",
    "detect_tesseract",
    "normalize_languages",
]
