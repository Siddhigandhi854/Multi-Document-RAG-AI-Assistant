import io
import os
from typing import Dict, List, Any, Optional
from pypdf import PdfReader
import docx

class IngestionError(Exception):
    """Custom exception for document ingestion issues."""
    pass

def clean_text(text: str) -> str:
    """Normalize whitespace and remove useless characters."""
    if not text:
        return ""
    # Normalize spaces and strip leading/trailing whitespace
    lines = [line.strip() for line in text.splitlines()]
    # Remove excessive blank lines
    cleaned_lines = []
    for line in lines:
        if line:
            cleaned_lines.append(line)
        elif not cleaned_lines or cleaned_lines[-1] != "":
            cleaned_lines.append("")
    
    cleaned_text = "\n".join(cleaned_lines).strip()
    return cleaned_text

def extract_txt(file_bytes: bytes, file_name: str) -> List[Dict[str, Any]]:
    """Extract text from TXT files."""
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = file_bytes.decode("latin-1")
        except Exception as e:
            raise IngestionError(f"Failed to decode TXT file {file_name}: {str(e)}")
            
    cleaned = clean_text(text)
    if not cleaned:
        raise IngestionError(f"Document {file_name} is empty or contains only whitespace.")
        
    return [{
        "text": cleaned,
        "metadata": {
            "source": file_name,
            "file_type": "txt",
            "page": None
        }
    }]

def extract_docx(file_bytes: bytes, file_name: str) -> List[Dict[str, Any]]:
    """Extract text from DOCX files."""
    try:
        doc = docx.Document(io.BytesIO(file_bytes))
    except Exception as e:
        raise IngestionError(f"Failed to parse DOCX file {file_name}: {str(e)}")
        
    paragraphs = [p.text for p in doc.paragraphs if p.text]
    text = "\n".join(paragraphs)
    cleaned = clean_text(text)
    if not cleaned:
        raise IngestionError(f"Document {file_name} is empty or contains only whitespace.")
        
    return [{
        "text": cleaned,
        "metadata": {
            "source": file_name,
            "file_type": "docx",
            "page": None
        }
    }]

def extract_pdf(file_bytes: bytes, file_name: str) -> List[Dict[str, Any]]:
    """Extract text page-by-page from PDF files."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as e:
        raise IngestionError(f"Failed to parse PDF file {file_name}: {str(e)}")
        
    pages_data = []
    num_pages = len(reader.pages)
    
    if num_pages == 0:
        raise IngestionError(f"PDF document {file_name} has no pages.")
        
    extracted_any_text = False
    
    for page_idx in range(num_pages):
        page = reader.pages[page_idx]
        try:
            page_text = page.extract_text() or ""
        except Exception as e:
            # Continue on individual page extraction errors, but log if needed
            page_text = ""
        
        cleaned = clean_text(page_text)
        
        # We index pages as 1-based index
        page_num = page_idx + 1
        
        if cleaned:
            extracted_any_text = True
            pages_data.append({
                "text": cleaned,
                "metadata": {
                    "source": file_name,
                    "file_type": "pdf",
                    "page": page_num
                }
            })
            
    if not extracted_any_text:
        raise IngestionError(f"PDF document {file_name} contains no extractable text.")
        
    return pages_data

def ingest_document(file_bytes: bytes, file_name: str) -> List[Dict[str, Any]]:
    """Ingest a document by file name extension, returning text and metadata page/document segments."""
    if not file_bytes:
        raise IngestionError(f"File {file_name} has size 0.")
        
    ext = os.path.splitext(file_name)[1].lower()
    
    if ext == ".pdf":
        return extract_pdf(file_bytes, file_name)
    elif ext == ".docx":
        return extract_docx(file_bytes, file_name)
    elif ext in [".txt", ".md"]:
        return extract_txt(file_bytes, file_name)
    else:
        raise IngestionError(f"Unsupported file format: {ext}. Only PDF, DOCX, and TXT are supported.")
