from __future__ import annotations

import io
import logging
import re
import threading
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import pymupdf
from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

logger = logging.getLogger(__name__)

# MuPDF C internals are not guaranteed thread-safe across concurrent document parses.
PDF_PARSE_LOCK = threading.Lock()

_BULLET_GLYPHS = (
    "\u2022",  # •
    "\u00b7",  # · (common PDF Helvetica bullet substitute)
    "\u2023",  # ‣
    "\u25aa",  # ▪
    "\u25e6",  # ◦
    "\u2219",  # ∙
    "\u25cf",  # ●
    "\uf0b7",  # Symbol font bullet
    "\uf0a7",  # Symbol font square
    "\uf0d8",  # Symbol font arrow
    "\u2043",  # ⁃
)
_BULLET_PATTERN = re.compile(
    rf"^[\s]*[{re.escape(''.join(_BULLET_GLYPHS))}][\s]*"
)
_ZERO_WIDTH_PATTERN = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_HORIZONTAL_SPACE_PATTERN = re.compile(r"[ \t\f\v]+")
_EXCESS_NEWLINES_PATTERN = re.compile(r"\n{3,}")
_REQUIRED_DOCX_MEMBERS = frozenset({"[Content_Types].xml", "word/document.xml"})
_MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MiB safety ceiling
_MAX_ZIP_ENTRIES = 1000

PDF_MIME = "application/pdf"
DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
_SUPPORTED_TYPES: dict[str, str] = {
    ".pdf": PDF_MIME,
    ".docx": DOCX_MIME,
}


class ResumeExtractionError(Exception):
    """Base error for resume text extraction failures."""

    status_code: int = 422

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class UnsupportedDocumentError(ResumeExtractionError):
    status_code = 415


class DocumentEmptyError(ResumeExtractionError):
    status_code = 422


class DocumentCorruptedError(ResumeExtractionError):
    status_code = 422


class StoredFileMissingError(ResumeExtractionError):
    status_code = 404


class InvalidStoragePathError(ResumeExtractionError):
    status_code = 400


class DocumentUnreadableError(ResumeExtractionError):
    status_code = 500


def normalize_extracted_text(text: str) -> str:
    """Normalize whitespace and formatting artifacts while preserving resume structure.

    Preserves section headings, bullet points, dates, and paragraph breaks while
    removing zero-width characters, repeated spaces, and excessive blank lines.
    """
    if not text:
        return ""

    # Standardize line endings and remove invisible artifacts.
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = _ZERO_WIDTH_PATTERN.sub("", cleaned)

    normalized_lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        if _BULLET_PATTERN.match(raw_line):
            line = _BULLET_PATTERN.sub("- ", raw_line, count=1)
        else:
            line = raw_line

        line = _HORIZONTAL_SPACE_PATTERN.sub(" ", line).strip()

        # Normalize standalone hyphen bullets with missing space (e.g., "-Built").
        if line.startswith("- "):
            line = "- " + line[2:].strip()

        normalized_lines.append(line)

    result = "\n".join(normalized_lines)
    result = _EXCESS_NEWLINES_PATTERN.sub("\n\n", result)
    return result.strip()


def resolve_stored_resume_path(upload_dir: str, storage_path: str | None) -> Path:
    """Safely resolve a stored relative resume path within upload_dir.

    Never accepts absolute paths or path traversal sequences, and never exposes
    internal filesystem paths in error messages.
    """
    if not storage_path or not storage_path.strip():
        raise InvalidStoragePathError("Stored resume file path is missing.")

    if "\x00" in storage_path:
        raise InvalidStoragePathError("Stored resume file path is invalid.")

    posix_rel = PurePosixPath(storage_path.replace("\\", "/"))
    win_rel = PureWindowsPath(storage_path)
    if (
        posix_rel.is_absolute()
        or win_rel.is_absolute()
        or bool(win_rel.drive)
        or ".." in posix_rel.parts
    ):
        raise InvalidStoragePathError("Stored resume file path is invalid.")

    upload_root = Path(upload_dir).resolve()
    target_path = (upload_root / Path(*posix_rel.parts)).resolve()

    if not target_path.is_relative_to(upload_root):
        raise InvalidStoragePathError("Stored resume file path is invalid.")

    if not target_path.exists() or not target_path.is_file():
        raise StoredFileMissingError("Stored resume file could not be found.")

    return target_path


def _extract_pdf_bytes(data: bytes) -> str:
    """Extract text from PDF bytes using PyMuPDF without executing content."""
    if not data:
        raise DocumentEmptyError("Resume PDF file is empty.")
    if not data.startswith(b"%PDF-"):
        raise DocumentCorruptedError("Resume file is not a valid PDF document.")

    try:
        with PDF_PARSE_LOCK:
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                if not doc.is_pdf:
                    raise DocumentCorruptedError(
                        "Resume file is not a valid PDF document."
                    )
                if doc.is_encrypted:
                    raise DocumentCorruptedError(
                        "Encrypted PDF resumes cannot be extracted."
                    )
                if doc.page_count < 1:
                    raise DocumentEmptyError("Resume PDF contains no pages.")

                pages: list[str] = []
                for page in doc:
                    page_text = page.get_text("text")
                    if page_text and page_text.strip():
                        pages.append(page_text)
    except ResumeExtractionError:
        raise
    except Exception as exc:
        logger.warning("PDF extraction failed: %s", type(exc).__name__)
        raise DocumentCorruptedError(
            "Resume PDF could not be parsed or is corrupted."
        ) from exc

    normalized = normalize_extracted_text("\n\n".join(pages))
    if not normalized:
        raise DocumentEmptyError(
            "No extractable text was found in the resume PDF."
        )
    return normalized


def _validate_docx_archive(data: bytes) -> None:
    """Validate DOCX ZIP container integrity and safety before parsing."""
    if not data:
        raise DocumentEmptyError("Resume DOCX file is empty.")

    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as archive:
            infos = archive.infolist()
            if len(infos) > _MAX_ZIP_ENTRIES:
                raise DocumentCorruptedError(
                    "Resume DOCX archive contains too many entries."
                )
            total_uncompressed = 0
            names: set[str] = set()
            for info in infos:
                entry = info.filename
                if entry.startswith(("/", "\\")) or ".." in PurePosixPath(
                    entry.replace("\\", "/")
                ).parts:
                    raise DocumentCorruptedError(
                        "Resume DOCX archive contains unsafe paths."
                    )
                total_uncompressed += info.file_size
                if total_uncompressed > _MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise DocumentCorruptedError(
                        "Resume DOCX archive exceeds safe size limits."
                    )
                names.add(entry)

            if not _REQUIRED_DOCX_MEMBERS.issubset(names):
                raise DocumentCorruptedError(
                    "Resume file does not have a valid DOCX structure."
                )
            if archive.testzip() is not None:
                raise DocumentCorruptedError("Resume DOCX archive is corrupted.")
    except ResumeExtractionError:
        raise
    except zipfile.BadZipFile as exc:
        raise DocumentCorruptedError(
            "Resume DOCX could not be parsed or is corrupted."
        ) from exc


def _paragraph_is_list_item(paragraph: Paragraph) -> bool:
    """Detect Word XML list numbering/bulleting on a paragraph."""
    p_pr = paragraph._p.pPr
    if p_pr is None:
        return False
    return p_pr.find(qn("w:numPr")) is not None


def _format_docx_paragraph(paragraph: Paragraph) -> str:
    text = paragraph.text
    if not text or not text.strip():
        return ""
    stripped = text.strip()
    if _paragraph_is_list_item(paragraph) and not _BULLET_PATTERN.match(stripped) and not stripped.startswith("- "):
        return f"- {stripped}"
    return stripped


def _extract_docx_table_lines(table: Table) -> list[str]:
    """Extract row text from a DOCX table while skipping duplicate merged cells."""
    lines: list[str] = []
    for row in table.rows:
        seen_cell_ids: set[int] = set()
        cell_texts: list[str] = []
        for cell in row.cells:
            cell_xml_id = id(cell._tc)
            if cell_xml_id in seen_cell_ids:
                continue
            seen_cell_ids.add(cell_xml_id)
            value = " | ".join(
                part
                for part in (_format_docx_paragraph(p) for p in cell.paragraphs)
                if part
            )
            if value:
                cell_texts.append(value)
        if cell_texts:
            lines.append(" | ".join(cell_texts))
    return lines


def _extract_docx_bytes(data: bytes) -> str:
    """Extract structured text from DOCX bytes preserving headings, bullets, and tables."""
    _validate_docx_archive(data)

    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:
        logger.warning("DOCX parsing failed: %s", type(exc).__name__)
        raise DocumentCorruptedError(
            "Resume DOCX could not be parsed or is corrupted."
        ) from exc

    blocks: list[str] = []

    # Include unique non-empty section headers (often hold candidate contact info).
    seen_headers: set[str] = set()
    for section in doc.sections:
        header_lines = [
            formatted
            for p in section.header.paragraphs
            if (formatted := _format_docx_paragraph(p))
        ]
        if header_lines:
            header_block = "\n".join(header_lines)
            if header_block not in seen_headers:
                seen_headers.add(header_block)
                blocks.append(header_block)

    # Walk body XML elements in document order to preserve heading/table placement.
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, doc)
            formatted = _format_docx_paragraph(paragraph)
            if formatted:
                blocks.append(formatted)
        elif child.tag == qn("w:tbl"):
            table = Table(child, doc)
            table_lines = _extract_docx_table_lines(table)
            if table_lines:
                blocks.append("\n".join(table_lines))

    normalized = normalize_extracted_text("\n\n".join(blocks))
    if not normalized:
        raise DocumentEmptyError(
            "No extractable text was found in the resume DOCX."
        )
    return normalized


def extract_text_from_file(file_path: Path, mime_type: str | None = None) -> str:
    """Extract normalized plain text from a stored PDF or DOCX resume file.

    Dispatches strictly by the server-stored file suffix and optional MIME type;
    never trusts user-provided original filenames.
    """
    extension = file_path.suffix.lower()
    expected_mime = _SUPPORTED_TYPES.get(extension)
    if expected_mime is None:
        raise UnsupportedDocumentError(
            "Unsupported resume file type. Only PDF and DOCX are supported."
        )

    if mime_type is not None:
        normalized_mime = mime_type.split(";", 1)[0].strip().lower()
        if normalized_mime != expected_mime:
            raise UnsupportedDocumentError(
                "Stored resume MIME type does not match its file extension."
            )

    try:
        data = file_path.read_bytes()
    except FileNotFoundError as exc:
        raise StoredFileMissingError("Stored resume file could not be found.") from exc
    except OSError as exc:
        logger.error("Failed reading stored resume file: %s", type(exc).__name__)
        raise DocumentUnreadableError("Stored resume file could not be read.") from exc

    if extension == ".pdf":
        return _extract_pdf_bytes(data)
    return _extract_docx_bytes(data)
