from io import BytesIO
from pypdf import PdfReader
from pathlib import Path

def load_document(uploaded_file):
    # 1. ADD THIS GUARD: Check if the input is a local file path
    if isinstance(uploaded_file, (str, Path)):
        path_obj = Path(uploaded_file)
        file_name = path_obj.name
        extension = path_obj.suffix.lower()
        file_bytes = path_obj.read_bytes()  # Reads local file from disk
    else:
        # This branch runs when uploaded via Streamlit/FastAPI web buffers
        file_name = uploaded_file.name
        extension = Path(file_name).suffix.lower()
        file_bytes = uploaded_file.getvalue()  # Reads from memory stream

    documents = []

    # 2. PDF extraction
    if extension == ".pdf":
        reader = PdfReader(BytesIO(file_bytes))

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": file_name,
                        "file_type": "pdf",
                        "page": page_num
                    }
                })
                
    # 3. Code, Text, & Markdown extraction
    elif extension in [
        ".txt", ".md", ".py", ".js",
        ".ts", ".java", ".cpp", ".c", ".html",
        ".css", ".sql"
    ]:
        try:
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1")
            
        if text.strip():
            documents.append({
                "text": text,
                "metadata": {
                    "source": file_name,
                    "file_type": extension[1:],
                    "page": None
                }
            })
    else:
        raise ValueError(f"Unsupported file type: {extension}")

    return documents

# Test line at the bottom of your file
if __name__ == "__main__":
    result = load_document(Path(r"C:\Users\vedant\Downloads\Vedant_Thamke_Resume.pdf"))
    print(result)
