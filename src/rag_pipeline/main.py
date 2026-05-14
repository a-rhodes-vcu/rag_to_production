"""
main.py

Entry point for the RAG pipeline. Wires all modules together and
runs a sample query. Keep this file thin — logic lives in modules.
"""




from rag_pipeline.config import PipelineConfig
from rag_pipeline.documents import load_documents
from rag_pipeline.logging_config import configure_logging
from rag_pipeline.pipeline import build_rag_pipeline
from rag_pipeline.prompts import RAG_TEMPLATE
from rag_pipeline.retriever import build_document_store, build_retriever
from rag_pipeline.runner import run_query_async
import asyncio
import argparse
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def main() -> None:
    """Sync entrypoint for the `rag-pipeline` console script and Docker ENTRYPOINT."""
    asyncio.run(_run_async())


async def _run_async() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True, help="Question to ask")
    parser.add_argument("--file", required=True, help="Path to CSV file")
    args = parser.parse_args()
    configure_logging()
    config = PipelineConfig()
    config.validate()

    documents = load_documents(args.file)
    store = build_document_store(documents)
    retriever = build_retriever(store, top_k=config.top_k)

    pipeline = build_rag_pipeline(
        retriever=retriever,
        prompt_template=RAG_TEMPLATE,
        api_key=config.anthropic_api_key,
    )

    replies = await run_query_async(pipeline, args.question)

    for reply in replies:
        print(reply.text)


if __name__ == "__main__":
    main()