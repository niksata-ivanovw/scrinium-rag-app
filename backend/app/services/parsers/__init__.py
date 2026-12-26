"""parsers - one module per file format, all returning the same list of blocks."""
import os
from typing import Optional

from app.services.parsers.common import Block
from app.services.parsers.docx_parser import read_blocks as _read_docx
from app.services.parsers.pdf_parser import PageReader, read_blocks as _read_pdf

PARSERS = {".docx": _read_docx, ".pdf": _read_pdf}
SUPPORTED = tuple(PARSERS)


def read_blocks(path: str, page_reader: Optional[PageReader] = None) -> list[Block]:
    """page_reader reads the scanned pages of a PDF; without one they are skipped."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in PARSERS:
        raise ValueError(f"Unsupported file type: {ext} (supported: {', '.join(SUPPORTED)})")
    if ext == ".pdf":
        return _read_pdf(path, page_reader)
    return PARSERS[ext](path)