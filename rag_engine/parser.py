import os
import re
from typing import List, Dict

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

class DocumentParser:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse_file(self, filepath: str) -> List[Dict]:
        """Reads a file and returns a list of chunks with metadata."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        ext = os.path.splitext(filepath)[1].lower()
        if ext == ".pdf":
            text = self._read_pdf(filepath)
        elif ext in [".txt", ".md"]:
            text = self._read_txt(filepath)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        # Clean text
        text = self._clean_text(text)
        
        # Chunk text
        chunks = self._chunk_text(text)
        
        # Add metadata
        filename = os.path.basename(filepath)
        return [{"id": f"{filename}_chunk_{i}", "text": chunk, "source": filename} 
                for i, chunk in enumerate(chunks)]

    def _read_pdf(self, filepath: str) -> str:
        if PyPDF2 is None:
            raise ImportError("PyPDF2 is not installed. Please install it to parse PDFs.")
        
        text = ""
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text

    def _read_txt(self, filepath: str) -> str:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()

    def _clean_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def _chunk_text(self, text: str) -> List[str]:
        # Simple word-based chunking
        words = text.split(' ')
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
            i += self.chunk_size - self.chunk_overlap
        return chunks
