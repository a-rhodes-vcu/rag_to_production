"""
documents.py

Document loading via a Haystack CSV ingestion pipeline.
Uses ChromaDocumentStore with persist_path for persistent storage.
"""

import logging
from pathlib import Path
from typing import List

from haystack import Document, Pipeline
from haystack.components.converters.csv import CSVToDocument
from haystack.components.preprocessors import CSVDocumentCleaner, CSVDocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack_integrations.document_stores.chroma import ChromaDocumentStore

logger = logging.getLogger(__name__)

CHROMA_PERSIST_PATH = "/app/chroma_db"

def build_document_store(persist_path: str = CHROMA_PERSIST_PATH) -> ChromaDocumentStore:
    """
    Create or connect to a persistent ChromaDocumentStore.

    Args:
        persist_path: Directory where Chroma will save data to disk.

    Returns:
        ChromaDocumentStore instance.
    """
    store = ChromaDocumentStore(persist_path=persist_path)
    logger.info("Connected to ChromaDocumentStore at: %s", persist_path)
    return store


def build_ingestion_pipeline(document_store: ChromaDocumentStore) -> Pipeline:
    """
    Assemble the CSV ingestion pipeline.
    """
    pipeline = Pipeline()

    pipeline.add_component(instance=CSVToDocument(), name="csv_file_converter")
    pipeline.add_component(instance=CSVDocumentSplitter(), name="splitter")
    pipeline.add_component(instance=CSVDocumentCleaner(), name="cleaner")
    pipeline.add_component(
        instance=DocumentWriter(document_store=document_store), name="writer"
    )

    pipeline.connect("csv_file_converter.documents", "splitter.documents")
    pipeline.connect("splitter.documents", "cleaner.documents")
    pipeline.connect("cleaner.documents", "writer.documents")

    logger.info("CSV ingestion pipeline assembled.")
    return pipeline


def load_documents(csv_path: str, persist_path: str = CHROMA_PERSIST_PATH) -> List[Document]:
    """
    Load documents from CSV only if not already persisted.
    Skips ingestion if documents already exist in the store.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    store = build_document_store(persist_path)

    # Skip ingestion if documents already exist
    existing = store.count_documents()
    if existing > 0:
        logger.info("Found %d existing document(s) in store, skipping ingestion.", existing)
        return store.filter_documents()

    logger.info("Loading documents from: %s", csv_path)
    pipeline = build_ingestion_pipeline(store)
    pipeline.run({"csv_file_converter": {"sources": [csv_path]}})

    documents = store.filter_documents()

    if not documents:
        raise ValueError(f"No documents were loaded from: {csv_path}")

    logger.info("Loaded %d document(s) from CSV.", len(documents))
    return documents