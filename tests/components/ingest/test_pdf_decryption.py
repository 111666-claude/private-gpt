"""Unit tests for one-time PDF password unlocking.

Covers the locally fixed encrypted fixture
(``tests/server/ingest/pdf_password_protected.pdf``, AES-256 with a known
password), wrong/missing passwords, the shipped empty-user-password
fixture, unsupported encryption handlers, non-PDF compatibility and
temporary-file cleanup.
"""

from pathlib import Path

import pytest

from private_gpt.components.ingest.pdf_decryption import (
    PdfEncryptionUnsupportedError,
    PdfIncorrectPasswordError,
    PdfPasswordRequiredError,
    unlock_pdf,
)
from private_gpt.components.ingest.progress.errors import (
    IngestionValidationErrors,
)
from private_gpt.components.ingest.utils import FileInfo, get_file_info

# tests/components/ingest/ -> tests/
_TESTS_FOLDER = Path(__file__).resolve().parents[2]
_SERVER_INGEST_FOLDER = _TESTS_FOLDER / "server" / "ingest"

ENCRYPTED_PDF = _SERVER_INGEST_FOLDER / "pdf_password_protected.pdf"
EMPTY_USER_PASSWORD_PDF = _SERVER_INGEST_FOLDER / "pdf_encrypted.pdf"
PLAIN_PDF = _SERVER_INGEST_FOLDER / "pdf_with_multiple_pages.pdf"

# Fixed password of the committed fixture. It deliberately contains a
# special character so leakage assertions are meaningful.
ENCRYPTED_PASSWORD = "Pgpt#Encrypt-2026"
WRONG_PASSWORD = "wrong-marker-password-xyz"


@pytest.fixture
def encrypted_file_info() -> FileInfo:
    return get_file_info(ENCRYPTED_PDF, ENCRYPTED_PDF.name)


def test_fixture_is_really_password_protected() -> None:
    """The committed fixture must be encrypted and reject the empty password."""
    from pypdf import PdfReader

    reader = PdfReader(str(ENCRYPTED_PDF))
    assert reader.is_encrypted is True
    assert reader.decrypt("") == 0
    assert reader.decrypt(ENCRYPTED_PASSWORD) in (1, 2)


def test_correct_password_unlocks_and_preserves_file_identity(
    encrypted_file_info: FileInfo,
) -> None:
    original_path = encrypted_file_info.file_data
    original_hash = encrypted_file_info.hash

    with unlock_pdf(encrypted_file_info, ENCRYPTED_PASSWORD) as unlocked:
        assert unlocked is not encrypted_file_info
        assert unlocked.file_data != original_path
        assert unlocked.file_data.exists()
        # The decrypted copy is a normal readable PDF with the document text.
        from pypdf import PdfReader

        reader = PdfReader(str(unlocked.file_data))
        assert reader.is_encrypted is False
        text = reader.pages[0].extract_text()
        assert "Pepe" in text
        # Identity used for dedup / citation metadata is preserved.
        assert unlocked.file_name == ENCRYPTED_PDF.name
        assert unlocked.extension == ".pdf"
        assert unlocked.hash == original_hash
        assert unlocked.config == encrypted_file_info.config

        decrypted_path = unlocked.file_data

    # The temporary decrypted copy is removed once parsing is done.
    assert not decrypted_path.exists()


def test_wrong_password_raises_explicit_safe_error(
    encrypted_file_info: FileInfo,
) -> None:
    with (
        pytest.raises(PdfIncorrectPasswordError) as exc_info,
        unlock_pdf(encrypted_file_info, WRONG_PASSWORD),
    ):
        pass

    error = exc_info.value
    assert error.error_code == (IngestionValidationErrors.PDF_PASSWORD_INCORRECT.value)
    assert error.details.errors == [
        IngestionValidationErrors.PDF_PASSWORD_INCORRECT.value
    ]
    # The message is explicit but never echoes the supplied password.
    assert "password is incorrect" in str(error).lower()
    assert WRONG_PASSWORD not in str(error)
    assert ENCRYPTED_PASSWORD not in str(error)


def test_missing_password_raises_required_error(encrypted_file_info: FileInfo) -> None:
    with (
        pytest.raises(PdfPasswordRequiredError) as exc_info,
        unlock_pdf(encrypted_file_info, None),
    ):
        pass
    assert exc_info.value.error_code == (
        IngestionValidationErrors.PDF_PASSWORD_REQUIRED.value
    )
    assert "requires a password" in str(exc_info.value).lower()


def test_empty_password_against_nonempty_user_password_fails(
    encrypted_file_info: FileInfo,
) -> None:
    with pytest.raises(PdfPasswordRequiredError), unlock_pdf(encrypted_file_info, ""):
        pass


def test_empty_user_password_fixture_unlocks_without_password() -> None:
    """The shipped pdf_encrypted.pdf uses AES-256 with an empty user password."""
    file_info = get_file_info(EMPTY_USER_PASSWORD_PDF, EMPTY_USER_PASSWORD_PDF.name)
    assert file_info.config["is_encrypted"] is True

    with unlock_pdf(file_info, None) as unlocked:
        from pypdf import PdfReader

        reader = PdfReader(str(unlocked.file_data))
        assert reader.is_encrypted is False
        assert "Placeholder" in reader.pages[0].extract_text()


def test_unencrypted_pdf_is_returned_unchanged() -> None:
    file_info = get_file_info(PLAIN_PDF, PLAIN_PDF.name)
    assert file_info.config["is_encrypted"] is False

    with unlock_pdf(file_info, None) as unlocked:
        assert unlocked is file_info
        assert unlocked.file_data == PLAIN_PDF


def test_non_pdf_extension_is_returned_unchanged(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    file_info = FileInfo(
        file_name="notes.txt",
        extension=".txt",
        file_data=txt_file,
    )

    with unlock_pdf(file_info, "whatever") as unlocked:
        assert unlocked is file_info
        assert unlocked.file_data == txt_file


def test_unsupported_encryption_filter_raises(tmp_path: Path) -> None:
    """A PDF whose Encrypt dictionary uses an unknown filter is explicit."""
    raw = ENCRYPTED_PDF.read_bytes()
    # Replace the Standard security handler filter with an unsupported one.
    tampered = raw.replace(b"/Filter /Standard", b"/Filter /PubSec", 1)
    assert tampered != raw

    tampered_path = tmp_path / "unsupported_encryption.pdf"
    tampered_path.write_bytes(tampered)
    file_info = FileInfo(
        file_name="unsupported.pdf",
        extension=".pdf",
        file_data=tampered_path,
    )
    with (
        pytest.raises(PdfEncryptionUnsupportedError) as exc_info,
        unlock_pdf(file_info, "any-password"),
    ):
        pass
    assert exc_info.value.error_code == (
        IngestionValidationErrors.PDF_ENCRYPTION_UNSUPPORTED.value
    )


def test_decrypt_time_unsupported_handler_mapped(
    monkeypatch: pytest.MonkeyPatch,
    encrypted_file_info: FileInfo,
) -> None:
    """A handler that raises NotImplementedError during decrypt is mapped."""
    import pypdf

    real_reader_cls = pypdf.PdfReader

    class UnsupportedReader(real_reader_cls):  # type: ignore[misc, type-arg]
        @property
        def is_encrypted(self) -> bool:
            return True

        def decrypt(self, password: str) -> int:
            raise NotImplementedError(
                "only Standard PDF encryption handler is available"
            )

    monkeypatch.setattr(pypdf, "PdfReader", UnsupportedReader)

    with (
        pytest.raises(PdfEncryptionUnsupportedError),
        unlock_pdf(encrypted_file_info, ENCRYPTED_PASSWORD),
    ):
        pass
