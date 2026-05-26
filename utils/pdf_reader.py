import fitz  # PyMuPDF
from typing import List, Dict

def extract_text_from_pdfs(pdf_files: List) -> List[Dict]:
    """
    Extracts raw text from a list of uploaded PDF file objects using PyMuPDF.
    
    Args:
        pdf_files: List of Streamlit UploadedFile objects (or similar file-like objects).
        
    Returns:
        List of dictionaries containing the filename, page number, and extracted text per page.
        Format: [{"filename": "doc1.pdf", "page": 1, "text": "..."}, ...]
    """
    extracted_data = []
    
    for pdf_file in pdf_files:
        # Read the file bytes directly from the uploaded file object
        file_bytes = pdf_file.read()
        
        # Open the PDF using fitz (PyMuPDF) from memory
        pdf_document = fitz.open(stream=file_bytes, filetype="pdf")
        
        for page_num in range(len(pdf_document)):
            page = pdf_document.load_page(page_num)
            text = page.get_text("text")
            
            # Clean up the text somewhat (basic whitespace normalization)
            if text:
                # Replace unusual whitespaces and strip
                text = " ".join(text.split())
                
                if text:
                    extracted_data.append({
                        "filename": pdf_file.name,
                        "page": page_num + 1,
                        "text": text
                    })
                
        pdf_document.close()
        
    return extracted_data
