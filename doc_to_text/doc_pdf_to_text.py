import os
import sys
from pathlib import Path

def convert_docx_to_text(file_path):
    """Convert DOCX file to text format."""
    try:
        from docx import Document
        
        doc = Document(file_path)
        text_content = []
        
        # Extract text from paragraphs
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_content.append(paragraph.text)
        
        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    if cell.text.strip():
                        row_text.append(cell.text.strip())
                if row_text:
                    text_content.append(" | ".join(row_text))
        
        return "\n".join(text_content)
    
    except ImportError:
        print("Error: python-docx library not installed.")
        print("Install it using: pip install python-docx")
        return None
    except Exception as e:
        print(f"Error reading DOCX file: {e}")
        return None

def convert_pdf_to_text(file_path):
    """Convert PDF file to text format."""
    try:
        import PyPDF2
        
        text_content = []
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            
            for page_num, page in enumerate(pdf_reader.pages, 1):
                text = page.extract_text()
                if text.strip():
                    text_content.append(f"\n--- Page {page_num} ---\n")
                    text_content.append(text)
        
        return "\n".join(text_content)
    
    except ImportError:
        print("Error: PyPDF2 library not installed.")
        print("Install it using: pip install PyPDF2")
        return None
    except Exception as e:
        print(f"Error reading PDF file: {e}")
        return None

def convert_file_to_text(input_file, output_file=None):
    """Convert DOC/DOCX or PDF file to text format."""
    file_path = Path(input_file)
    
    if not file_path.exists():
        print(f"Error: File '{input_file}' not found.")
        return False
    
    # Determine file type
    file_ext = file_path.suffix.lower()
    
    if file_ext in ['.docx', '.doc']:
        print(f"Converting DOCX file: {file_path.name}")
        text_content = convert_docx_to_text(file_path)
    elif file_ext == '.pdf':
        print(f"Converting PDF file: {file_path.name}")
        text_content = convert_pdf_to_text(file_path)
    else:
        print(f"Error: Unsupported file format '{file_ext}'. Supported formats: .doc, .docx, .pdf")
        return False
    
    if text_content is None:
        return False
    
    # Determine output filename
    if output_file is None:
        output_file = file_path.with_suffix('.txt')
    
    # Write to text file
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(text_content)
        print(f"Successfully converted to: {output_file}")
        print(f"Text length: {len(text_content)} characters")
        return True
    except Exception as e:
        print(f"Error writing output file: {e}")
        return False

def main():
    """Main function to handle command line arguments or process all files in directory."""
    if len(sys.argv) > 1:
        # Process specific file(s) provided as arguments
        for file_path in sys.argv[1:]:
            convert_file_to_text(file_path)
    else:
        # Process all DOC/DOCX/PDF files in current directory
        current_dir = Path('.')
        files_found = False
        
        for ext in ['.docx', '.doc', '.pdf']:
            for file_path in current_dir.glob(f'*{ext}'):
                files_found = True
                convert_file_to_text(file_path)
        
        if not files_found:
            print("No DOC, DOCX, or PDF files found in the current directory.")
            print("\nUsage:")
            print("  python convert_to_text.py                    # Convert all files in current directory")
            print("  python convert_to_text.py file.docx          # Convert specific file")
            print("  python convert_to_text.py file1.docx file2.pdf  # Convert multiple files")

if __name__ == "__main__":
    main()