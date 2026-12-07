import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from mathwriting_rl import paper_input


def small_pdf(*lines):
    """A font and a one-line text stream per page, with a real cross-reference table."""
    page_ids = [4 + i * 2 for i in range(len(lines))]
    children = " ".join(f"{i} 0 R" for i in page_ids)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{children}] /Count {len(lines)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for page_id, line in zip(page_ids, lines):
        stream = f"BT /F1 12 Tf 20 200 Td ({line}) Tj ET".encode()
        objects.extend([
            (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 240] "
             f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>").encode(),
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        ])
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(pdf)


class PaperInputTests(unittest.TestCase):
    def test_chunks_cover_utf8_source_in_order_and_prefer_section_boundaries(self):
        source = "First proof λ 😀.\n" * 450 + "# Second result\n" + "Another sentence.\n" * 500
        content = b"\xef\xbb\xbf" + source.replace("\n", "\r\n").encode()
        paper = paper_input.extract_paper("proofs.MD", content)
        chunks = paper["chunks"]
        self.assertEqual("".join(chunk["text"] for chunk in chunks), source)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(chunks[1]["text"].startswith("# Second result\n"))
        self.assertTrue(all(len(chunk["text"]) <= paper_input.PAPER_CHUNK_CHARACTERS for chunk in chunks))
        self.assertIn("lines 1–450", chunks[0]["label"])
        self.assertIsNone(paper["page_count"])
        self.assertIsNone(chunks[0]["page_start"])

    def test_long_unbroken_token_keeps_the_final_character(self):
        limit = paper_input.PAPER_CHUNK_CHARACTERS
        paper = paper_input.extract_paper("proof.txt", b"x" * (2 * limit) + b"z")
        self.assertEqual([len(c["text"]) for c in paper["chunks"]], [limit, limit, 1])
        self.assertEqual(paper["chunks"][-1]["text"], "z")

    def test_tex_remains_literal_and_external_references_are_reported(self):
        source = r"\input{unprovided} $n^2$"
        paper = paper_input.extract_paper("proof.tex", source.encode())
        self.assertEqual(paper["chunks"][0]["text"], source)
        self.assertIn("other files", " ".join(paper["warnings"]))

    def test_rejects_bad_filenames_content_and_sizes(self):
        for name, content in [("../proof.tex", b"a"), ("dir\\a.pdf", b"a"), ("p.zip", b"a"),
                              ("proof.txt", b" "), ("empty.pdf", b""), ("bad.PDF", b"not pdf"),
                              ("bad.txt", b"\xff"), ("binary.tex", b"x\0ab")]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                paper_input.extract_paper(name, content)
        with patch.object(paper_input, "PAPER_MAX_BYTES", 3), self.assertRaisesRegex(ValueError, "20 MiB"):
            paper_input.extract_paper("long.txt", b"xxxx")
        with patch.object(paper_input, "PAPER_MAX_CHARACTERS", 3), self.assertRaisesRegex(ValueError, "characters"):
            paper_input.extract_paper("long.txt", b"xxxx")

    @unittest.skipUnless(shutil.which("pdftotext"), "requires Poppler's pdftotext")
    def test_pdf_real_extraction_reports_blank_pages_and_original_page_numbers(self):
        data = small_pdf("First theorem.", "", "Last theorem.")
        with patch.object(paper_input, "PAPER_CHUNK_CHARACTERS", 16):
            paper = paper_input.extract_paper("whole paper.pdf", data)
        self.assertEqual(paper["page_count"], 3)
        self.assertEqual([chunk["text"].strip() for chunk in paper["chunks"]],
                         ["First theorem.", "Last theorem."])
        self.assertEqual([(c["page_start"], c["page_end"]) for c in paper["chunks"]], [(1, 1), (3, 3)])
        self.assertIn("pages 2", " ".join(paper["warnings"]))
        self.assertIn("formulas", " ".join(paper["warnings"]))
        with self.assertRaisesRegex(ValueError, "OCR"):
            paper_input.extract_paper("scan.pdf", small_pdf("", ""))
        with self.assertRaisesRegex(ValueError, "could not be read"):
            paper_input.extract_paper("broken.pdf", b"%PDF-1.4\ninvalid")

    def test_parser_unavailable_and_extraction_resource_limits(self):
        with patch.object(subprocess, "Popen", side_effect=FileNotFoundError), self.assertRaisesRegex(RuntimeError, "Poppler"):
            paper_input.extract_paper("doc.pdf", b"%PDF-1.4")
        launch = subprocess.Popen
        for child, timeout, expected in [("import time; time.sleep(10)", 0.1, "timed out"),
                                         ("print('X' * 1000)", 5, "characters")]:
            def start_worker(args, **kwargs):
                return launch([sys.executable, "-c", child], **kwargs)

            with (self.subTest(child=child), patch.object(subprocess, "Popen", side_effect=start_worker),
                  patch.object(paper_input, "PAPER_MAX_CHARACTERS", 10),
                  patch.object(paper_input, "PDF_TIMEOUT_SECONDS", timeout),
                  self.assertRaisesRegex(ValueError, expected)):
                paper_input.extract_paper("doc.pdf", b"%PDF-1.4")
