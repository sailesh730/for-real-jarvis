
"""Large-document RAG: extract, index, search and delete documents."""

import os
import uuid
from pathlib import Path
from typing import Iterator

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

# ================= CONFIGURATION =================

DATA_DIR = Path(__file__).resolve().parent / "data"
VECTOR_DIR = DATA_DIR / "chroma"

COLLECTION_NAME = "uploaded_documents"

try:
    MAX_UPLOAD_MB = max(100, int(os.getenv("MAX_UPLOAD_MB", "100")))
except ValueError:
    MAX_UPLOAD_MB = 100
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

BATCH_SIZE = 64


# ================= FILE VALIDATION =================

def validate_file(file_path: str) -> Path:
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError("Uploaded document does not exist.")

    size = path.stat().st_size

    if size > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File exceeds the {MAX_UPLOAD_MB} MB upload limit. "
            f"Current size: {size / (1024 * 1024):.2f} MB."
        )

    allowed = {
        ".pdf", ".docx", ".txt", ".md", ".py", ".csv"
    }

    if path.suffix.lower() not in allowed:
        raise ValueError("Unsupported document format.")

    if size == 0:
        raise ValueError("Uploaded file is empty.")

    return path


# ================= EMBEDDINGS =================

import os
from langchain_huggingface import HuggingFaceEmbeddings

def _get_embeddings():

    model_name = os.getenv(
        "RAG_EMBEDDING_MODEL",
        "BAAI/bge-small-en-v1.5"
    )

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32
        }
    )

# ================= VECTOR DATABASE =================

def _vector_store() -> Chroma:

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_DIR),
        embedding_function=_get_embeddings()
    )


# ================= TEXT EXTRACTION =================

def _iter_document_text(
    file_path: Path
) -> Iterator[tuple[int, str]]:

    extension = file_path.suffix.lower()

    # PDF: Extract one page at a time
    if extension == ".pdf":

        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        ocr_document = None
        try:
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if not text.strip():
                    if ocr_document is None:
                        try:
                            import pypdfium2 as pdfium
                            import pytesseract
                        except ImportError as exc:
                            raise RuntimeError(
                                "This scanned PDF needs local OCR. Install pypdfium2 and pytesseract, "
                                "and install the Tesseract OCR application."
                            ) from exc
                        tesseract_command = os.getenv("TESSERACT_CMD", "").strip()
                        if not tesseract_command and os.name == "nt":
                            standard_path = (
                                Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                                / "Tesseract-OCR"
                                / "tesseract.exe"
                            )
                            if standard_path.is_file():
                                tesseract_command = str(standard_path)
                        if tesseract_command:
                            pytesseract.pytesseract.tesseract_cmd = tesseract_command
                        ocr_document = pdfium.PdfDocument(str(file_path))

                    rendered_page = ocr_document[page_number - 1]
                    try:
                        bitmap = rendered_page.render(scale=2)
                        image = bitmap.to_pil()
                        try:
                            text = pytesseract.image_to_string(
                                image,
                                lang=os.getenv("RAG_OCR_LANG", "eng"),
                            )
                        except pytesseract.TesseractNotFoundError as exc:
                            raise RuntimeError(
                                "Tesseract OCR is not installed or is not available on PATH."
                            ) from exc
                        finally:
                            image.close()
                            bitmap.close()
                    finally:
                        rendered_page.close()

                if text.strip():
                    yield page_number, text
        finally:
            if ocr_document is not None:
                ocr_document.close()

    # DOCX
    elif extension == ".docx":

        from docx import Document as WordDocument

        document = WordDocument(str(file_path))

        text_parts = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        for table in document.tables:

            for row in table.rows:

                text_parts.append(
                    " | ".join(
                        cell.text for cell in row.cells
                    )
                )

        text = "\n".join(text_parts)

        if text.strip():
            yield 1, text

    # TXT, MD, PY, CSV
    else:

        with open(
            file_path,
            "r",
            encoding="utf-8-sig",
            errors="replace"
        ) as file:

            for line_number, line in enumerate(
                file,
                start=1
            ):

                if line.strip():
                    yield line_number, line


# ================= TEXT CHUNKING =================

def _split_text(text: str) -> list[str]:

    chunks = []
    start = 0

    while start < len(text):

        end = min(
            start + CHUNK_SIZE,
            len(text)
        )

        if end < len(text):

            boundary = max(
                text.rfind(
                    "\n",
                    start + CHUNK_SIZE // 2,
                    end
                ),
                text.rfind(
                    " ",
                    start + CHUNK_SIZE // 2,
                    end
                )
            )

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(
            end - CHUNK_OVERLAP,
            start + 1
        )

    return chunks


# ================= DOCUMENT INDEXING =================

def add_document_to_rag(
    file_path: str,
    thread_id: str,
    source_name: str | None = None,
) -> dict[str, int]:

    if not thread_id:
        raise ValueError(
            "Conversation ID is required."
        )

    path = validate_file(file_path)

    name = source_name or path.name

    vector_store = _vector_store()

    batch_documents = []
    batch_ids = []

    total_chunks = 0
    total_pages = 0

    def save_batch():

        nonlocal total_chunks

        if not batch_documents:
            return

        vector_store.add_documents(
            documents=batch_documents,
            ids=batch_ids
        )

        total_chunks += len(batch_documents)

        batch_documents.clear()
        batch_ids.clear()

    # Process pages/lines incrementally
    for page_number, text in _iter_document_text(path):

        total_pages += 1

        chunks = _split_text(text)

        for chunk_index, chunk in enumerate(chunks):

            document = Document(
                page_content=chunk,
                metadata={
                    "thread_id": thread_id,
                    "source": name,
                    "page": page_number,
                    "chunk": chunk_index,
                    "file_type": path.suffix.lower()
                }
            )

            batch_documents.append(document)
            batch_ids.append(uuid.uuid4().hex)

            if len(batch_documents) >= BATCH_SIZE:
                save_batch()

    # Save remaining documents
    save_batch()

    if total_chunks == 0:
        raise ValueError(
            "No extractable text found. "
            "Scanned PDFs require OCR."
        )

    return {
        "chunks": total_chunks,
        "pages": total_pages
    }


# ================= DOCUMENT SEARCH =================

@tool
def search_uploaded_document(
    query: str,
    config: RunnableConfig
) -> str:
    """Search documents belonging to the current conversation."""

    thread_id = (
        config.get("configurable") or {}
    ).get("thread_id")

    if not isinstance(thread_id, str) or not thread_id:
        return "Document search failed: conversation ID unavailable."

    query = query.strip()

    if not query:
        return "Please enter a search query."

    results = _vector_store().similarity_search(
        query,
        k=5,
        filter={
            "thread_id": thread_id
        }
    )

    if not results:
        return (
            "No matching content found in uploaded documents."
        )

    output = []

    for document in results:

        output.append(
            f"Source: {document.metadata.get('source', 'Unknown')}\n"
            f"Page: {document.metadata.get('page', 'Unknown')}\n"
            f"Content:\n{document.page_content}"
        )

    return "\n\n---\n\n".join(output)


# ================= DOCUMENT DELETION =================

def delete_thread_documents(
    thread_id: str
) -> None:
    """Delete all document chunks belonging to one conversation."""

    if not thread_id or not VECTOR_DIR.exists():
        return

    _vector_store().delete(
        where={
            "thread_id": thread_id
        }
    )


# ================= DOCUMENT STATUS =================

def get_document_status(
    thread_id: str
) -> dict:

    if not thread_id or not VECTOR_DIR.exists():
        return {"chunks": 0}

    results = _vector_store().get(
        where={
            "thread_id": thread_id
        },
        include=["metadatas"]
    )

    return {
        "chunks": len(results.get("ids", []))
    }
