"""Document parsing layer — PDF, TXT/MD, and OCR for images.

This is the "document intelligence" entry point. Each parser returns
plain text; the pipeline downstream is format-agnostic.
"""
import io
import logging

logger = logging.getLogger(__name__)


class UnsupportedFormatError(Exception):
    pass


def parse_pdf(data: bytes) -> str:
    """Extract text from a PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise UnsupportedFormatError("pypdf not installed — run: pip install pypdf") from exc

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n\n".join(pages)


def parse_image_ocr(data: bytes) -> str:
    """OCR an image with Tesseract (optional dependency).

    Swap-in point for Azure AI Document Intelligence:
    replace this body with a call to the `azure-ai-documentintelligence` SDK.
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise UnsupportedFormatError(
            "OCR requires Pillow + pytesseract and the tesseract binary. "
            "Install: pip install pillow pytesseract && apt-get install tesseract-ocr"
        ) from exc

    image = Image.open(io.BytesIO(data))
    return pytesseract.image_to_string(image)


def parse_text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


PARSERS = {
    "application/pdf": parse_pdf,
    "text/plain": parse_text,
    "text/markdown": parse_text,
    "image/png": parse_image_ocr,
    "image/jpeg": parse_image_ocr,
    "image/tiff": parse_image_ocr,
}

EXTENSION_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def detect_content_type(filename: str, declared: str | None = None) -> str:
    if declared and declared in PARSERS:
        return declared
    for ext, ctype in EXTENSION_CONTENT_TYPES.items():
        if filename.lower().endswith(ext):
            return ctype
    return "text/plain"


def parse_document(filename: str, data: bytes, content_type: str | None = None) -> tuple[str, str]:
    """Return (extracted_text, resolved_content_type)."""
    ctype = detect_content_type(filename, content_type)
    parser = PARSERS.get(ctype)
    if parser is None:
        raise UnsupportedFormatError(f"No parser for content type: {ctype}")
    text = parser(data)
    logger.info("Parsed document", extra={"ctx_filename": filename, "ctx_content_type": ctype, "ctx_chars": len(text)})
    return text, ctype
