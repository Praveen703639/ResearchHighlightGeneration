import pymupdf
import pytest

from src.inference.pdf_extractor import (
    extract_pdf_text,
    PDFExtractionError,
)


def create_pdf_bytes(text=None):
    document = pymupdf.open()
    page = document.new_page()

    if text is not None:
        page.insert_text((72, 72), text)

    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes


def test_extract_text_from_valid_pdf():
    pdf_bytes = create_pdf_bytes(
        "Research highlight generation using transformers."
    )

    result = extract_pdf_text(pdf_bytes)

    assert "Research highlight generation" in result["text"]
    assert result["page_count"] == 1
    assert result["nonempty_pages"] == 1
    assert result["character_count"] > 0


def test_empty_pdf_upload():
    with pytest.raises(PDFExtractionError, match="empty"):
        extract_pdf_text(b"")


def test_invalid_pdf():
    with pytest.raises(PDFExtractionError, match="Could not read"):
        extract_pdf_text(b"This is not a valid PDF")


def test_pdf_without_selectable_text():
    pdf_bytes = create_pdf_bytes()

    with pytest.raises(PDFExtractionError, match="No selectable text"):
        extract_pdf_text(pdf_bytes)


def test_pdf_with_multiple_pages():
    document = pymupdf.open()

    for text in ["First research page", "Second research page"]:
        page = document.new_page()
        page.insert_text((72, 72), text)

    pdf_bytes = document.tobytes()
    document.close()

    result = extract_pdf_text(pdf_bytes)

    assert result["page_count"] == 2
    assert result["nonempty_pages"] == 2
    assert "First research page" in result["text"]
    assert "Second research page" in result["text"]


def test_password_protected_pdf():
    document = pymupdf.open()
    document.new_page()

    pdf_bytes = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="owner",
    )
    document.close()

    with pytest.raises(PDFExtractionError, match="password-protected"):
        extract_pdf_text(pdf_bytes)


def test_unexpected_extraction_error(monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Simulated PDF parsing failure")

    monkeypatch.setattr(pymupdf, "open", raise_error)

    with pytest.raises(
        PDFExtractionError,
        match="Could not read this PDF",
    ):
        extract_pdf_text(b"valid-looking-input")
