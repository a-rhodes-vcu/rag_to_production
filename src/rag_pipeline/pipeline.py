"""
pipeline.py

RAG pipeline factory. Responsible only for assembling and connecting
Haystack components — no business logic lives here.
"""

import logging

from haystack import Pipeline
from haystack.components.builders.prompt_builder import PromptBuilder
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.utils import Secret
from haystack_integrations.components.generators.anthropic import AnthropicChatGenerator

logger = logging.getLogger(__name__)


def build_rag_pipeline(
    retriever: InMemoryBM25Retriever,
    prompt_template: str,
    api_key: str,
) -> Pipeline:
    """
    Assemble the retrieval-augmented generation pipeline.

    Args:
        retriever:       Configured BM25 (or other) retriever.
        prompt_template: Jinja2 prompt template string.
        api_key:         Anthropic API key (wrapped in Secret, never logged).

    Returns:
        Connected and ready-to-run Haystack Pipeline.
    """
    prompt_builder = PromptBuilder(template=prompt_template)
    llm = AnthropicChatGenerator(api_key=Secret.from_token(api_key))

    pipeline = Pipeline()
    pipeline.add_component("retriever", retriever)
    pipeline.add_component("prompt_builder", prompt_builder)
    pipeline.add_component("llm", llm)

    pipeline.connect("retriever", "prompt_builder.documents")
    pipeline.connect("prompt_builder", "llm")

    logger.info("RAG pipeline assembled successfully.")
    return pipeline
