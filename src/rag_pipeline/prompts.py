"""
prompts.py

All prompt templates live here. Keeping them separate means prompt
engineers can iterate on templates without touching pipeline logic.
Short, simple prompt for now leaving for future improvements.
"""

RAG_TEMPLATE = """
Given the following information, answer the question.

Context:
{% for document in documents %}
    {{ document.content }}
{% endfor %}

Question: {{ query }}?
"""