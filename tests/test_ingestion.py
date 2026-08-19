import pytest
import os
import docx
from src.ingestion import ingest_document, IngestionError, clean_text

def test_clean_text():
    """Verify that redundant whitespace and excessive newlines are correctly stripped."""
    assert clean_text("  hello   world  ") == "hello   world"
    assert clean_text("\n\nhello\n\n\nworld\n") == "hello\n\nworld"
    assert clean_text(" ") == ""
    assert clean_text(None) == ""

def test_ingest_txt():
    """Verify text files are read and metadata is preserved."""
    txt_bytes = b"Hello, this is a plain text document."
    results = ingest_document(txt_bytes, "manual.txt")
    assert len(results) == 1
    assert results[0]["text"] == "Hello, this is a plain text document."
    assert results[0]["metadata"]["source"] == "manual.txt"
    assert results[0]["metadata"]["file_type"] == "txt"
    assert results[0]["metadata"]["page"] is None

def test_ingest_empty_txt():
    """Verify empty text files raise an IngestionError."""
    with pytest.raises(IngestionError) as exc_info:
        ingest_document(b"", "empty.txt")
    assert "size 0" in str(exc_info.value).lower()

def test_ingest_unsupported():
    """Verify unsupported extensions raise an IngestionError."""
    with pytest.raises(IngestionError) as exc_info:
        ingest_document(b"raw data", "image.png")
    assert "unsupported file format" in str(exc_info.value).lower()

def test_ingest_pdf():
    """Verify that pypdf correctly extracts text and page numbers from a valid minimal PDF."""
    pdf_bytes = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> /MediaBox [0 0 612 792] /Contents 4 0 R >>
endobj
4 0 obj
<< /Length 300 >>
stream
BT
/F1 12 Tf
72 712 Td
(Test PDF Content on Page 1) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000120 00000 n
0000000273 00000 n
trailer
<< /Size 5 /Root 1 0 R >>
startxref
348
%%EOF
"""
    results = ingest_document(pdf_bytes, "test.pdf")
    assert len(results) == 1
    assert "Test PDF Content on Page 1" in results[0]["text"]
    assert results[0]["metadata"]["source"] == "test.pdf"
    assert results[0]["metadata"]["page"] == 1
    assert results[0]["metadata"]["file_type"] == "pdf"

def test_ingest_docx(tmp_path):
    """Verify python-docx correctly extracts paragraph text and sets metadata."""
    doc_path = tmp_path / "test.docx"
    doc = docx.Document()
    doc.add_paragraph("This is a paragraph in the docx document.")
    doc.save(doc_path)

    with open(doc_path, "rb") as f:
        docx_bytes = f.read()

    results = ingest_document(docx_bytes, "test.docx")
    assert len(results) == 1
    assert "This is a paragraph in the docx document." in results[0]["text"]
    assert results[0]["metadata"]["source"] == "test.docx"
    assert results[0]["metadata"]["page"] is None
    assert results[0]["metadata"]["file_type"] == "docx"
