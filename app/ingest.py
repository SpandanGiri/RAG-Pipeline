import os
import time
from pathlib import Path

import chromadb
import pymupdf4llm
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

load_dotenv()

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 80
DELAY_SECONDS = 65


def chunk_markdown(md_text: str, source_name: str):
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    sections = header_splitter.split_text(md_text)
    for s in sections:
        s.metadata["source"] = source_name

    char_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return char_splitter.split_documents(sections)


def index_chunks(chunks, vector_store: Chroma, embedding_env: str):
    if embedding_env == "local":
        vector_store.add_documents(chunks)
        print(f"Indexed {len(chunks)}/{len(chunks)} chunks (local)")
    else:
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            vector_store.add_documents(batch)
            print(f"Indexed {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks (cloud)")
            if i + BATCH_SIZE < len(chunks):
                time.sleep(DELAY_SECONDS)


def ingest_single_file(file_path: Path, vector_store: Chroma, embedding_env: str):
    """Used by FastAPI BackgroundTasks for POST /documents."""
    try:
        if file_path.suffix.lower() == ".pdf":
            md_text = pymupdf4llm.to_markdown(str(file_path))
        else:
            md_text = file_path.read_text(encoding="utf-8")

        chunks = chunk_markdown(md_text, source_name=file_path.name)
        index_chunks(chunks, vector_store, embedding_env)
    except Exception as e:
        print(f"[ERROR] Failed to ingest {file_path.name}: {e}")


def ingest_directory(root: str):
    """Used by CLI for bulk indexing."""
    embedding_env = os.getenv("EMBEDDING_ENV", "local").lower()
    chroma_client = chromadb.HttpClient(host="localhost", port=8001)

    if embedding_env == "local":
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"local_files_only": True},
        )
        collection_name = "rag_docs_local"
    else:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            output_dimensionality=768,
        )
        collection_name = "rag_docs_cloud"

    vector_store = Chroma(
        client=chroma_client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )

    all_chunks = []
    for file_path in Path(root).rglob("*.md"):
        md_text = file_path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(md_text, source_name=file_path.name))

    print(f"Total chunks to embed: {len(all_chunks)}")
    index_chunks(all_chunks, vector_store, embedding_env)


if __name__ == "__main__":
    ingest_directory("corpus/docs")