"""
Document loader for college knowledge base
"""
from pathlib import Path
from typing import List, Dict, Optional
import re

class DocumentLoader:
    """Loads documents from various formats"""
    
    def __init__(self, knowledge_base_path: str):
        self.kb_path = Path(knowledge_base_path)
        self.supported_extensions = {'.pdf', '.txt', '.md', '.html', '.htm', '.docx'}
    
    def load_all_documents(self) -> List[Dict]:
        """Load all documents from knowledge base"""
        documents = []
        
        for file_path in self.kb_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                try:
                    content = self._load_file(file_path)
                    if content:
                        documents.append({
                            'content': content,
                            'source': str(file_path.relative_to(self.kb_path)),
                            'category': file_path.parent.name,
                            'filename': file_path.name,
                            'file_path': str(file_path)
                        })
                        print(f"Loaded: {file_path.relative_to(self.kb_path)}")
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        print(f"\nTotal documents loaded: {len(documents)}")
        return documents
    
    def _load_file(self, file_path: Path) -> Optional[str]:
        """Load content from a single file"""
        ext = file_path.suffix.lower()
        
        if ext == '.txt' or ext == '.md':
            return self._load_text_file(file_path)
        elif ext == '.html' or ext == '.htm':
            return self._load_html_file(file_path)
        elif ext == '.pdf':
            return self._load_pdf_file(file_path)
        elif ext == '.docx':
            return self._load_docx_file(file_path)
        return None
    
    def _load_text_file(self, file_path: Path) -> str:
        """Load text or markdown file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def _load_html_file(self, file_path: Path) -> str:
        """Load HTML file and extract text"""
        from bs4 import BeautifulSoup
        
        with open(file_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text
        text = soup.get_text()
        
        # Clean whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return text
    
    def _load_pdf_file(self, file_path: Path) -> str:
        """Load PDF file and extract text"""
        try:
            import PyPDF2
            
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except ImportError:
            # Fallback to pdfplumber
            import pdfplumber
            
            with pdfplumber.open(file_path) as pdf:
                text = ""
                for page in pdf.pages:
                    text += page.extract_text() + "\n"
                return text
    
    def _load_docx_file(self, file_path: Path) -> str:
        """Load DOCX file"""
        from docx import Document
        
        doc = Document(file_path)
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
        return text
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters (keep basic punctuation)
        text = re.sub(r'[^\w\s.,;:!?()\-/\n]', '', text)
        
        # Normalize newlines
        text = text.replace('\n\n\n', '\n\n')
        
        return text.strip()
