"""Read a single local manuscript into quoted, navigable review passages."""

import re
import subprocess
import tempfile
import threading
from bisect import bisect_right
from pathlib import Path


PAPER_MAX_BYTES = 20 * 1024 * 1024
PAPER_MAX_CHARACTERS = 500_000
PAPER_CHUNK_CHARACTERS = 12_000
PDF_TIMEOUT_SECONDS = 30

_SECTION_BREAK = re.compile(r"^(?=\#{1,6}[ \t]+|\\(?:chapter|section|subsection)\*?\{)", re.M)
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_INVALID_TEXT = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")


def _character_limit() -> ValueError:
    return ValueError(f"Use a paper with at most {PAPER_MAX_CHARACTERS:,} extracted characters.")


def _pdf_pages(content: bytes) -> list[str]:
    """Use Poppler's reading order and page breaks; never execute the uploaded name."""
    if b"%PDF-" not in content[:1024]:
        raise ValueError("This file does not have a PDF header. Choose a valid PDF or text file.")
    with tempfile.TemporaryFile() as source:
        source.write(content)
        source.seek(0)
        try:
            process = subprocess.Popen(
                ["pdftotext", "-enc", "UTF-8", "-eol", "unix", "-", "-"],
                stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise RuntimeError("PDF extraction requires Poppler's pdftotext. Install it or upload the text or LaTeX source.") from exc

        # Limit bytes while reading, before decoding. A small compressed PDF can
        # expand to far more text than either the upload or the character limit.
        with process:
            expired = threading.Event()

            def expire():
                expired.set()
                process.kill()

            timer = threading.Timer(PDF_TIMEOUT_SECONDS, expire)
            timer.daemon = True
            timer.start()
            try:
                max_output = 4 * PAPER_MAX_CHARACTERS
                raw = process.stdout.read(max_output + 1)
                if len(raw) > max_output:
                    raise _character_limit()
                code = process.wait()
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()
            if expired.is_set():
                raise ValueError("PDF extraction timed out. Try a text or LaTeX version of the paper.")
            if code:
                raise ValueError("The PDF could not be read. Try an unlocked PDF or its text or LaTeX source.")
    try:
        text = raw.decode("utf-8").removesuffix("\f")
    except UnicodeDecodeError as exc:
        raise ValueError("The PDF text could not be decoded. Try a text or LaTeX version.") from exc
    if len(text) > PAPER_MAX_CHARACTERS:
        raise _character_limit()
    if text.count("\f") >= 2000:
        raise ValueError("Use a PDF of up to 2,000 pages.")
    return [page.strip("\n") for page in text.split("\f")]


def _chunk_end(text: str, start: int) -> int:
    end = min(start + PAPER_CHUNK_CHARACTERS, len(text))
    if end == len(text):
        return end
    # Prefer a structure boundary near the end, without making tiny requests
    # for every paragraph or page. A single long token still makes progress.
    lower = start + PAPER_CHUNK_CHARACTERS // 2
    for boundary in (_SECTION_BREAK, _PARAGRAPH_BREAK):
        last = None
        for match in boundary.finditer(text, lower, end):
            last = match.end()
        if last is not None:
            return last
    for boundary in ("\n", " "):
        position = text.rfind(boundary, lower, end)
        if position >= 0:
            return position + 1
    return end


def extract_paper(filename: str, content: bytes) -> dict:
    """Return locally extracted chunks; the text in each is its quote source."""
    if (not isinstance(filename, str) or not filename or len(filename) > 255
            or not filename.isprintable() or "/" in filename or "\\" in filename):
        raise ValueError("Choose a paper file with a valid filename.")
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md", ".tex"}:
        raise ValueError("Choose a PDF, LaTeX (.tex), Markdown (.md), or plain text (.txt) file.")
    if not isinstance(content, bytes) or not content:
        raise ValueError("The selected file is empty.")
    if len(content) > PAPER_MAX_BYTES:
        raise ValueError("Choose a paper of up to 20 MiB.")

    warnings = []
    page_starts = []
    page_count = None
    if suffix == ".pdf":
        pages = _pdf_pages(content)
        page_count = len(pages)
        blank = []
        offset = 0
        for number, page in enumerate(pages, start=1):
            page_starts.append(offset)
            offset += len(page) + 2
            if not page.strip():
                blank.append(number)
        if len(blank) == page_count:
            raise ValueError("This PDF has no extractable text. Run OCR on a scanned PDF or upload the text or LaTeX source.")
        if blank:
            examples = ", ".join(map(str, blank[:12]))
            if len(blank) > 12:
                examples += f", … ({len(blank)} pages total)"
            warnings.append(f"No text was extracted from PDF pages {examples}. Use OCR or the source to review those pages.")
        warnings.append("PDF review uses extracted text. Check formulas, figures and reading order against the original.")
        text = "\n\n".join(pages)
    else:
        if len(content) > 4 * PAPER_MAX_CHARACTERS + 3:
            raise _character_limit()
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Save the text or LaTeX file as UTF-8 and upload it again.") from exc
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if _INVALID_TEXT.search(text):
            raise ValueError("This file contains binary or control characters. Choose a UTF-8 text file.")
        if suffix == ".tex" and re.search(r"\\(?:input|include|subfile|bibliography|addbibresource)\b", text):
            warnings.append("This LaTeX file references other files. Upload the compiled PDF or a combined source to include their content.")
    if len(text) > PAPER_MAX_CHARACTERS:
        raise _character_limit()
    if not text.strip():
        raise ValueError("The file contains no text to review.")

    line_starts = [0, *(match.end() for match in re.finditer("\n", text))] if not page_starts else []
    chunks = []
    start = 0
    while start < len(text):
        end = _chunk_end(text, start)
        part = text[start:end]
        trimmed = part.rstrip()
        if trimmed:
            first = end - len(part.lstrip())
            last = start + len(trimmed) - 1
            page_start = page_end = None
            if page_starts:
                page_start = bisect_right(page_starts, first)
                page_end = bisect_right(page_starts, last)
                location = f"page {page_start}" if page_start == page_end else f"pages {page_start}–{page_end}"
            else:
                first_line = bisect_right(line_starts, first)
                last_line = bisect_right(line_starts, last)
                location = f"line {first_line}" if first_line == last_line else f"lines {first_line}–{last_line}"
            chunks.append({"text": part, "label": f"Part {len(chunks) + 1} · {location}",
                           "page_start": page_start, "page_end": page_end})
        start = end
    return {"filename": filename, "page_count": page_count, "chunks": chunks, "warnings": warnings}
