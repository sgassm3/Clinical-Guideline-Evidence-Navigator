"""Load source pages and turn them into traceable evidence passages."""

from .chunking import EvidencePassage, chunk_page, ingest_catalog
from .sources import Source, load_sources, read_source_page

__all__ = [
    "EvidencePassage",
    "Source",
    "chunk_page",
    "ingest_catalog",
    "load_sources",
    "read_source_page",
]

