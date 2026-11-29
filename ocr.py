"""PDF text extraction with an OCR fallback for scanned (image-only) pages."""
import io
import os
import shutil

from pypdf import PdfReader

MIN_TEXT_CHARS = 30   # pages with less text than this are treated as scanned
OCR_DPI = 200         # higher = more accurate but slower and uses more memory
TESSERACT_PATHS = [
    r"D:\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
]


def _get_tesseract():
    """Return a ready pytesseract module, or raise if Tesseract is missing."""
    import pytesseract

    cmd = os.getenv("TESSERACT_CMD")
    if not cmd and not shutil.which("tesseract"):
        for path in TESSERACT_PATHS:
            if os.path.exists(path):
                cmd = path
                break
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd

    pytesseract.get_tesseract_version()  # raises if the program is not found
    return pytesseract


def extract_pages(data, use_ocr=True, progress=None):
    """
    Read every page of a PDF given as bytes.

    Returns (pages, ocr_pages, ocr_error):
      pages      -> [{"page": 1, "text": "..."}, ...]
      ocr_pages  -> how many pages were read with OCR
      ocr_error  -> None, or a short message if OCR could not run
    progress(done, total) is called after each page if provided.
    """
    reader = PdfReader(io.BytesIO(data))
    total = len(reader.pages)

    pages = []
    ocr_pages = 0
    ocr_error = None
    tess = None
    doc = None

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if use_ocr and ocr_error is None and len(text.strip()) < MIN_TEXT_CHARS:
            try:
                if tess is None:
                    tess = _get_tesseract()
                    try:
                        import pymupdf  # renders a page to an image
                    except ImportError:
                        import fitz as pymupdf
                    doc = pymupdf.open(stream=data, filetype="pdf")
                from PIL import Image

                pix = doc[i].get_pixmap(dpi=OCR_DPI)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text = tess.image_to_string(img, lang=os.getenv("OCR_LANG", "eng"))
                ocr_pages += 1
            except Exception as e:
                ocr_error = f"{type(e).__name__}: {e}"

        pages.append({"page": i + 1, "text": text})
        if progress:
            progress(i + 1, total)

    if doc is not None:
        doc.close()
    return pages, ocr_pages, ocr_error