"""
runner.py

Query execution logic. Keeps pipeline invocation separate from
assembly, making it easy to mock in tests.
"""

from typing import List
from haystack import Pipeline
import asyncio
import logging
import httpx

logger = logging.getLogger(__name__)


async def run_query_async(pipeline: Pipeline, query: str) -> List[str]:
    """
    Execute a single query through the RAG pipeline.

    Args:
        pipeline: Assembled and connected Haystack Pipeline.
        query:    Natural language question to answer.

    Returns:
        List of reply strings from the LLM.

    Raises:
        KeyError: If the pipeline output structure is unexpected.
        RuntimeError: If the pipeline returns no replies.
    """
    loop = asyncio.get_event_loop()
    logger.info("Running query: %s", query)

    # Run the synchronous Haystack pipeline in a thread pool
    # so it doesn't block the event loop
    results = await loop.run_in_executor(
        None,  # uses default ThreadPoolExecutor
        lambda: pipeline.run({
            "retriever": {"query": query},
            "prompt_builder": {"query": query}
        })
    )

    replies: List[str] = results["llm"]["replies"]

    if not replies:
        raise RuntimeError("Pipeline returned no replies for query: %s" % query)

    logger.info("Received %d reply(ies) from LLM.", len(replies))
    return replies

async def run_queries_async(pipeline: Pipeline, queries: list[str]) -> list:
    """Run multiple queries concurrently instead of one at a time."""
    tasks = [run_query_async(pipeline, query) for query in queries]
    return await asyncio.gather(*tasks)
