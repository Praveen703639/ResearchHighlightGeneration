import pymupdf


class PDFExtractionError(Exception):
    """Raised when PDF text extraction cannot be completed."""


def extract_pdf_text(pdf_bytes: bytes) -> dict:
    """Extract selectable text and metadata from an uploaded PDF."""

    if not pdf_bytes:
        raise PDFExtractionError("The uploaded PDF is empty.")

    try:
        document = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf",
        )

        try:
            if document.is_encrypted:
                raise PDFExtractionError(
                    "This PDF is password-protected. "
                    "Please upload an unlocked PDF."
                )

            if document.page_count == 0:
                raise PDFExtractionError(
                    "The PDF does not contain any pages."
                )

            page_texts = [
                page.get_text("text")
                for page in document
            ]

            extracted_text = "\n".join(page_texts).strip()

            if not extracted_text:
                raise PDFExtractionError(
                    "No selectable text was found. "
                    "This may be a scanned PDF. "
                    "OCR support is not available yet."
                )

            return {
                "text": extracted_text,
                "page_count": document.page_count,
                "character_count": len(extracted_text),
                "nonempty_pages": sum(
                    bool(text.strip()) for text in page_texts
                ),
            }

        finally:
            document.close()

    except PDFExtractionError:
        raise

    except Exception as exc:
        raise PDFExtractionError(
            f"Could not read this PDF: {exc}"
        ) from exc
