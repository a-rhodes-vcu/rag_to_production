"""
retriever.py

Document store construction and BM25 retriever setup.
Swap the retriever class here (e.g. to a vector retriever) without
touching any other part of the pipeline.
"""

import logging
from typing import List

from haystack import Document
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

logger = logging.getLogger(__name__)


def build_document_store(documents: List[Document]) -> InMemoryDocumentStore:
    """
    Create and populate an in-memory document store.

    Args:
        documents: List of Haystack Document objects to index.

    Returns:
        Populated InMemoryDocumentStore.
    """
    store = InMemoryDocumentStore()
    store.write_documents(documents)
    logger.info("Document store initialised with %d document(s).", len(documents))
    return store


def build_retriever(
    document_store: InMemoryDocumentStore,
    top_k: int = 5,
) -> InMemoryBM25Retriever:
    """
    Build a BM25 retriever over the given document store.

    Args:
        document_store: Populated document store to search over.
        top_k:          Number of documents to retrieve per query.

    Returns:
        Configured InMemoryBM25Retriever.
    """
    logger.info("Building BM25 retriever (top_k=%d).", top_k)
    return InMemoryBM25Retriever(document_store=document_store, top_k=top_k)
