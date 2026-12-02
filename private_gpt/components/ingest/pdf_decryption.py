"""One-time password unlocking for password-protected PDF ingestion.

The ingestion pipeline previously only flagged encrypted PDFs with a
``SPECIAL_ENCRYPTED_FILE`` warning and then let the generic reader chain
fail on the locked bytes, so an encrypted document could never reach the
searchable knowledge base.

This module owns the single unlock step:

* the caller supplies a per-request password (never persisted on the
  ``FileInfo``, node metadata, logs or task results);
* the password is verified with ``pypdf``;
* on success a **decrypted temporary copy** is handed to the normal PDF
  reader chain (pdf-inspector / markitdown / docling / vision), so
  parsing, chunking, indexing and citation metadata behave exactly like
  an ordinary PDF;
* wrong passwords and unsupported encryption handlers raise
  :class:`PdfPasswordError` subclasses *before* any index write happens;
* the decrypted temporary file is always removed when the parsing block
  exits.

The exception messages are safe for clients, logs and Celery failure
results: they describe the failure category but never echo the supplied
password or any key material.
"""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from private_gpt.artifact_index.artifact_exception import InvalidFileError
from private_gpt.components.ingest.progress.errors import (
    IngestionValidationErrors,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from private_gpt.components.ingest.utils import FileInfo

logger = logging.getLogger(__name__)

_PDF_EXTENSION = ".pdf"


class PdfPasswordError(InvalidFileError):
    """Base class for explicit PDF unlock failures.

    Carries the stable ingestion error code (mirrored in
    ``details.errors`` like every other :class:`InvalidFileError`) and a
    human-readable message that is safe to propagate through HTTP error
    payloads and asynchronous task results.
    """

    error_code: str = IngestionValidationErrors.PDF_PASSWORD_INCORRECT.value

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        code = error_code or self.error_code
        super().__init__(errors=[code])
        self.safe_message = message
        self.error_code = code

    def __str__(self) -> str:
        return self.safe_message


class PdfPasswordRequiredError(PdfPasswordError):
    """The PDF is encrypted but no usable password was supplied."""

    error_code = IngestionValidationErrors.PDF_PASSWORD_REQUIRED.value

    def __init__(self) -> None:
        super().__init__(
            "The PDF is encrypted and requires a password. Provide the "
            "one-time PDF password with the ingestion request and try again."
        )


class PdfIncorrectPasswordError(PdfPasswordError):
    """The supplied password did not unlock the PDF."""

    error_code = IngestionValidationErrors.PDF_PASSWORD_INCORRECT.value

    def __init__(self) -> None:
        super().__init__(
            "The PDF password is incorrect. Provide the correct one-time "
            "PDF password and try again."
        )


class PdfEncryptionUnsupportedError(PdfPasswordError):
    """The PDF uses an encryption handler the pipeline cannot decrypt."""

    error_code = IngestionValidationErrors.PDF_ENCRYPTION_UNSUPPORTED.value

    def __init__(self, detail: str | None = None) -> None:
        message = (
            "The PDF uses an encryption method that is not supported by this "
            "ingestion pipeline."
        )
        # ``detail`` only names the handler/filter (e.g. pypdf's
        # "only Standard PDF encryption handler is available"); it never
        # contains the password.
        if detail:
            message = f"{message} ({detail})"
        super().__init__(message)


def is_encrypted_pdf(file_data: Path) -> bool:
    """Return whether *file_data* is an encrypted PDF.

    Uses pypdf's own encryption detection. Returns ``False`` when pypdf is
    unavailable or the file cannot be read as a PDF so the regular
    validation/reader chain keeps owning malformed-file handling.
    """
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - pypdf is a core ingest dependency
        return False

    try:
        return bool(PdfReader(str(file_data)).is_encrypted)
    except NotImplementedError:
        # An unknown encryption filter already means "encrypted, unsupported".
        return True
    except Exception:
        return False


def _safe_unlink(path: Path) -> None:
    """Remove a temporary decrypted PDF, never raising from cleanup."""
    try:
        path.unlink(missing_ok=True)
    except Exception as exc:  # pragma: no cover - best-effort cleanup
        logger.warning(
            "Failed to remove temporary decrypted PDF %s: %s",
            path,
            type(exc).__name__,
        )


def _write_decrypted_copy(reader: Any) -> Path:
    """Write the unlocked *reader* pages to a new unencrypted temp PDF."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    # ``append`` copies pages and document structure from the decrypted
    # reader; the resulting writer is not encrypted.
    writer.append(reader)

    fd, tmp_name = tempfile.mkstemp(prefix="pgpt-pdf-unlocked-", suffix=".pdf")
    os.close(fd)
    decrypted_path = Path(tmp_name)
    try:
        with decrypted_path.open("wb") as handle:
            writer.write(handle)
    except Exception:
        _safe_unlink(decrypted_path)
        raise
    return decrypted_path


@contextmanager
def unlock_pdf(
    file_info: FileInfo,
    password: str | None,
) -> Iterator[FileInfo]:
    """Yield a :class:`FileInfo` pointing at a readable copy of the PDF.

    For non-PDF files and unencrypted PDFs the original ``file_info`` is
    yielded unchanged (zero behaviour change for existing paths).

    For encrypted PDFs the password is verified and a decrypted temporary
    copy is produced. The yielded ``FileInfo`` keeps the original file
    name, extension, hash and config (only ``file_data`` is replaced), so
    deduplication, source metadata and citation handling stay identical
    to a normal ingestion. The temporary copy is deleted on exit.

    Raises :class:`PdfPasswordError` subclasses for missing/wrong
    passwords or unsupported encryption before any parsing/indexing.
    """
    extension = (file_info.extension or "").lower()
    if extension != _PDF_EXTENSION:
        yield file_info
        return

    source_path = file_info.file_data

    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - pypdf is a core ingest dependency
        # Let the reader chain report the missing dependency as before.
        yield file_info
        return

    try:
        reader = PdfReader(str(source_path))
    except NotImplementedError as exc:
        raise PdfEncryptionUnsupportedError(str(exc)) from exc
    except Exception:
        # Malformed/non-PDF bytes are reported by validation or the reader
        # chain; do not turn them into password errors here.
        yield file_info
        return

    if not reader.is_encrypted:
        yield file_info
        return

    # An empty password is attempted for PDFs whose user password is empty
    # (e.g. fixtures encrypted with an owner password only). An explicit
    # None/"" against a genuinely password-protected PDF then fails with
    # the "password required" error.
    candidate_password = password if password else ""

    try:
        unlock_result = reader.decrypt(candidate_password)
    except NotImplementedError as exc:
        raise PdfEncryptionUnsupportedError(str(exc)) from exc
    except Exception as exc:
        raise PdfEncryptionUnsupportedError(f"{type(exc).__name__}: {exc}") from exc

    # pypdf returns 0 when neither user nor owner password matched,
    # 1 for the user password and 2 for the owner password.
    if not unlock_result:
        if not password:
            raise PdfPasswordRequiredError()
        raise PdfIncorrectPasswordError()

    decrypted_path = _write_decrypted_copy(reader)
    logger.info(
        "Encrypted PDF unlocked for ingestion: file_name=%s",
        file_info.file_name or source_path.name,
    )

    unlocked_info = file_info.model_copy(update={"file_data": decrypted_path})
    try:
        yield unlocked_info
    finally:
        _safe_unlink(decrypted_path)
