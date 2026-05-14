"""
logging_config.py

Centralised logging setup. Import and call configure_logging() once in
main.py — all other modules just use logging.getLogger(__name__).
"""

import logging
import sys


def configure_logging(level: int = logging.INFO) -> None:
    """
    Configure root logger with a consistent format.

    Args:
        level: Logging level (default: INFO).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
