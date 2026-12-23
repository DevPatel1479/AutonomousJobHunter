from __future__ import annotations

import hashlib
import io
import logging
import uuid
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import pymupdf
from fastapi import UploadFile
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import Candidate, ResumeVersion

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 64 * 1024  # 64 KiB
_MAX_ZIP_EXPANSION_RATIO = 10
_MAX_ZIP_ENTRIES = 1000
_ZIP_SIGNATURES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_REQUIRED_DOCX_MEMBERS = frozenset({"[Content_Types].xml", "word/document.xml"})

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
}


class ResumeUploadError(Exception):
    """Base error raised for rejected resume uploads."""

    status_code: int = 400

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class CandidateNotFoundError(ResumeUploadError):
    status_code = 404


class InvalidResumeFileError(ResumeUploadError):
    status_code = 400


class UnsupportedResumeTypeError(ResumeUploadError):
    status_code = 415


class ResumeTooLargeError(ResumeUploadError):
    status_code = 413


class DuplicateResumeError(ResumeUploadError):
    status_code = 409


class ResumeStorageError(ResumeUploadError):
    status_code = 500


def sanitize_original_filename(raw_filename: str | None) -> str:
    """Strip path components and control characters for safe display metadata only."""
    if not raw_filename:
        raise InvalidResumeFileError("Uploaded file must include a filename.")

    cleaned = "".join(
        ch for ch in raw_filename if ord(ch) >= 32 and ord(ch) != 127
    ).strip()
    if not cleaned:
        raise InvalidResumeFileError("Uploaded file must include a valid filename.")

    # Handle both Windows and POSIX separators regardless of host OS.
    basename = PureWindowsPath(PurePosixPath(cleaned).name).name
    if not basename or basename in {".", ".."}:
        raise InvalidResumeFileError("Uploaded file must include a valid filename.")

    if len(basename) > 255:
        stem, dot, ext = basename.rpartition(".")
        if dot:
            keep = max(1, 255 - len(ext) - 1)
            basename = f"{stem[:keep]}.{ext}"
        else:
            basename = basename[:255]

    return basename


def validate_extension_and_mime(filename: str, content_type: str | None) -> tuple[str, str]:
    """Validate allowed file extension and confirm MIME type matches."""
    extension = Path(filename).suffix.lower()
    expected_mime = ALLOWED_EXTENSIONS.get(extension)
    if expected_mime is None:
        raise UnsupportedResumeTypeError(
            "Only PDF (.pdf) and DOCX (.docx) resume files are allowed."
        )

    normalized_mime = (
        content_type.split(";", 1)[0].strip().lower() if content_type else ""
    )
    if normalized_mime != expected_mime:
        raise UnsupportedResumeTypeError(
            "Uploaded file MIME type does not match its file extension."
        )

    return extension, expected_mime


async def read_bounded_upload(upload: UploadFile, max_size_bytes: int) -> bytes:
    """Read an UploadFile in chunks without exceeding max_size_bytes."""
    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        chunk = await upload.read(_CHUNK_SIZE)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_size_bytes:
            raise ResumeTooLargeError(
                f"File exceeds the maximum allowed size of {max_size_bytes} bytes."
            )
        chunks.append(chunk)

    if total_bytes == 0:
        raise InvalidResumeFileError("Uploaded file is empty.")

    return b"".join(chunks)


def _validate_pdf_content(content: bytes) -> None:
    """Verify PDF magic header and basic container readability without extraction."""
    if not content.startswith(b"%PDF-"):
        raise InvalidResumeFileError("File content is not a valid PDF document.")

    try:
        from app.services.resume_extraction import PDF_PARSE_LOCK

        with PDF_PARSE_LOCK:
            with pymupdf.open(stream=content, filetype="pdf") as doc:
                if not doc.is_pdf or doc.is_encrypted or doc.page_count < 1:
                    raise InvalidResumeFileError(
                        "Uploaded PDF must be an unencrypted document with at least one page."
                    )
    except InvalidResumeFileError:
        raise
    except Exception as exc:
        raise InvalidResumeFileError(
            "File content is corrupted or not a valid PDF document."
        ) from exc


def _validate_docx_content(content: bytes, max_size_bytes: int) -> None:
    """Verify DOCX ZIP signature, OOXML structure, CRC integrity, and zip safety."""
    if not content.startswith(_ZIP_SIGNATURES):
        raise InvalidResumeFileError("File content is not a valid DOCX document.")

    max_uncompressed = max_size_bytes * _MAX_ZIP_EXPANSION_RATIO

    try:
        with zipfile.ZipFile(io.BytesIO(content), "r") as archive:
            infos = archive.infolist()
            if len(infos) > _MAX_ZIP_ENTRIES:
                raise InvalidResumeFileError(
                    "DOCX archive contains too many entries."
                )
            member_names: set[str] = set()
            total_uncompressed = 0

            for info in infos:
                name = info.filename
                if name.startswith(("/", "\\")) or ".." in PurePosixPath(
                    name.replace("\\", "/")
                ).parts:
                    raise InvalidResumeFileError(
                        "DOCX archive contains unsafe entry paths."
                    )
                total_uncompressed += info.file_size
                if total_uncompressed > max_uncompressed:
                    raise InvalidResumeFileError(
                        "DOCX archive exceeds safe uncompressed size limits."
                    )
                member_names.add(name)

            if not _REQUIRED_DOCX_MEMBERS.issubset(member_names):
                raise InvalidResumeFileError(
                    "File content does not match a valid DOCX structure."
                )

            if archive.testzip() is not None:
                raise InvalidResumeFileError("DOCX archive is corrupted.")
    except zipfile.BadZipFile as exc:
        raise InvalidResumeFileError(
            "File content is corrupted or not a valid DOCX document."
        ) from exc


def validate_file_content(content: bytes, extension: str, max_size_bytes: int) -> None:
    """Dispatch actual file-content validation based on the canonical extension."""
    if extension == ".pdf":
        _validate_pdf_content(content)
    elif extension == ".docx":
        _validate_docx_content(content, max_size_bytes)
    else:
        raise UnsupportedResumeTypeError(
            "Only PDF (.pdf) and DOCX (.docx) resume files are allowed."
        )


def _resolve_safe_storage_paths(
    upload_dir: str,
    candidate_id: uuid.UUID,
    extension: str,
) -> tuple[str, Path]:
    """Generate a server-side UUID filename and verify it stays inside upload_dir."""
    upload_root = Path(upload_dir).resolve()
    server_filename = f"{uuid.uuid4().hex}{extension}"
    relative_path = Path(str(candidate_id)) / server_filename
    target_path = (upload_root / relative_path).resolve()

    if not target_path.is_relative_to(upload_root):
        raise InvalidResumeFileError("Invalid storage path resolved for upload.")

    return relative_path.as_posix(), target_path


def _write_file_exclusively(target_path: Path, content: bytes) -> None:
    """Write uploaded bytes without ever overwriting an existing file."""
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "xb") as file_obj:
            file_obj.write(content)
    except OSError as exc:
        logger.error("Resume file write failed: %s", type(exc).__name__)
        raise ResumeStorageError("Failed to store uploaded resume file.") from exc


def _cleanup_file(target_path: Path) -> None:
    """Remove a newly written file after a database failure."""
    try:
        target_path.unlink(missing_ok=True)
    except OSError as exc:
        logger.error("Resume orphan file cleanup failed: %s", type(exc).__name__)


async def save_resume_upload(
    db: Session,
    settings: Settings,
    candidate_id: uuid.UUID,
    upload: UploadFile,
) -> ResumeVersion:
    """Validate, store, and record a new historical ResumeVersion for a candidate."""
    # 1. Validate candidate existence before reading/storing any file.
    candidate = db.get(Candidate, candidate_id)
    if candidate is None:
        raise CandidateNotFoundError("Candidate not found.")

    # 2. Validate user-supplied filename metadata and extension/MIME match.
    safe_original_filename = sanitize_original_filename(upload.filename)
    extension, canonical_mime = validate_extension_and_mime(
        safe_original_filename,
        upload.content_type,
    )

    # 3. Read file with bounded size check.
    content = await read_bounded_upload(upload, settings.max_upload_size_bytes)

    # 4. Validate actual file content structure.
    validate_file_content(content, extension, settings.max_upload_size_bytes)

    # 4b. Optional ClamAV malware scan (no-op returning "not_scanned" if disabled).
    from app.services.malware_scan import scan_bytes_for_malware

    scan_bytes_for_malware(content, settings)

    # 5. Compute SHA-256 hash and reject duplicate uploads for the same candidate.
    file_hash = hashlib.sha256(content).hexdigest()
    existing_duplicate = db.scalar(
        select(ResumeVersion.id).where(
            ResumeVersion.candidate_id == candidate.id,
            ResumeVersion.file_hash == file_hash,
        )
    )
    if existing_duplicate is not None:
        raise DuplicateResumeError(
            "This exact resume file has already been uploaded for the candidate."
        )

    # 6. Write file under a server-generated filename inside upload_dir.
    relative_storage_path, target_path = _resolve_safe_storage_paths(
        settings.upload_dir,
        candidate.id,
        extension,
    )
    _write_file_exclusively(target_path, content)

    # 7. Save ResumeVersion atomically; remove the file if DB persistence fails.
    try:
        # Serialize concurrent uploads per candidate on PostgreSQL (no-op on SQLite).
        db.scalar(
            select(Candidate.id)
            .where(Candidate.id == candidate.id)
            .with_for_update()
        )
        current_max_version = db.scalar(
            select(func.coalesce(func.max(ResumeVersion.version_number), 0)).where(
                ResumeVersion.candidate_id == candidate.id
            )
        )
        next_version = int(current_max_version or 0) + 1

        # Keep all prior ResumeVersion rows and files intact while moving active flag.
        db.execute(
            update(ResumeVersion)
            .where(
                ResumeVersion.candidate_id == candidate.id,
                ResumeVersion.is_active.is_(True),
            )
            .values(is_active=False)
        )

        resume_version = ResumeVersion(
            candidate_id=candidate.id,
            version_number=next_version,
            original_filename=safe_original_filename,
            mime_type=canonical_mime,
            storage_path=relative_storage_path,
            file_hash=file_hash,
            raw_text="",
            structured_data=None,
            is_active=True,
        )
        db.add(resume_version)
        db.commit()
        db.refresh(resume_version)
        return resume_version
    except IntegrityError as exc:
        db.rollback()
        _cleanup_file(target_path)
        logger.warning("Resume version integrity conflict: %s", type(exc).__name__)
        raise DuplicateResumeError(
            "Resume upload conflicted with an existing version. Please retry."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        _cleanup_file(target_path)
        logger.error("Resume database persistence failed: %s", type(exc).__name__)
        raise ResumeStorageError("Failed to save resume metadata.") from exc
    except Exception:
        db.rollback()
        _cleanup_file(target_path)
        raise
