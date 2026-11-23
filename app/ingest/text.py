"""PDF/TXT bytes -> clean text with a page map.

Uploads are parsed in memory. Contract text is never written to disk as a path and never
reaches a shell.
"""

from __future__ import annotations

import bisect
import io
import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from pypdf import PdfReader
from pypdf.errors import PdfReadError

log = logging.getLogger(__name__)

SourceType = Literal["pdf", "txt"]
PAGE_SEPARATOR = "\n\n"
MIN_TEXT_CHARS = 40

# control characters except \t \n \f
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")


class IngestError(ValueError):
    """A problem with the uploaded file. The message is safe to show to the user."""


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    start: int
    end: int


@dataclass
class Document:
    text: str
    source_type: SourceType
    pages: list[Page] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.pages:
            self.pages = [Page(1, 0, len(self.text))]
        self._starts = [p.start for p in self.pages]

    def page_at(self, offset: int) -> int:
        """1-based page number for a character offset."""
        i = bisect.bisect_right(self._starts, max(offset, 0)) - 1
        return self.pages[max(i, 0)].number

    def page_map(self) -> list[list[int]]:
        return [[p.number, p.start, p.end] for p in self.pages]

    @classmethod
    def from_page_map(
        cls, text: str, source_type: SourceType, page_map: list[list[int]]
    ) -> Document:
        return cls(text, source_type, [Page(n, s, e) for n, s, e in page_map])


def clean_text(raw: str) -> str:
    """Minimal cleaning, so offsets stay close to the source: unify line endings and remove
    control characters. Spaces and line breaks are kept as they are."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    return _CONTROL.sub("", text)


def _decode_txt(data: bytes) -> str:
    if b"\x00" in data[:8192]:
        raise IngestError("This .txt file looks binary (it contains NUL bytes).")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def read_txt(data: bytes) -> Document:
    text = clean_text(_decode_txt(data))
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise IngestError("The file has almost no text.")
    # Form feeds mark page breaks in text exported from PDFs.
    pages: list[Page] = []
    start = 0
    for n, part in enumerate(text.split("\f"), start=1):
        pages.append(Page(n, start, start + len(part)))
        start += len(part) + 1
    return Document(text, "txt", pages)


def read_pdf(data: bytes) -> Document:
    if not data.lstrip()[:5].startswith(b"%PDF-"):
        raise IngestError("This file is not a valid PDF (missing %PDF header).")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError("This PDF is password-protected. Upload an unlocked copy.")
        page_texts = [clean_text(p.extract_text() or "") for p in reader.pages]
    except IngestError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as e:
        log.info("pdf parse failed: %s", type(e).__name__)
        raise IngestError(
            "Could not read this PDF (the file is damaged or not a standard PDF). "
            "Try re-saving it as PDF, or upload a .txt file."
        ) from e
    if not page_texts:
        raise IngestError("This PDF has no pages.")

    parts: list[str] = []
    pages: list[Page] = []
    pos = 0
    for n, t in enumerate(page_texts, start=1):
        if n > 1:
            parts.append(PAGE_SEPARATOR)
            pos += len(PAGE_SEPARATOR)
        parts.append(t)
        pages.append(Page(n, pos, pos + len(t)))
        pos += len(t)
    text = "".join(parts)
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise IngestError(
            "This PDF has no extractable text (it may be a scanned image). "
            "OCR is not supported; upload a text-based PDF or a .txt file."
        )
    return Document(text, "pdf", pages)


def sniff_type(data: bytes, filename: str) -> SourceType:
    name = filename.lower()
    if data.lstrip()[:5].startswith(b"%PDF-"):
        return "pdf"
    if name.endswith(".pdf"):
        raise IngestError("This file has a .pdf name but is not a PDF.")
    if name.endswith(".txt"):
        return "txt"
    raise IngestError("Unsupported file type. Upload a PDF or a .txt file.")


def extract_document(data: bytes, filename: str) -> Document:
    kind = sniff_type(data, filename)
    return read_pdf(data) if kind == "pdf" else read_txt(data)
