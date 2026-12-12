"""Read the source catalog and fetch the pages listed in it."""

from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml
from bs4 import BeautifulSoup


@dataclass(frozen=True)
class Source:
    """A source entry and the metadata needed to cite it later."""

    id: str
    title: str
    url: str
    publisher: str
    source_type: str
    topics: tuple[str, ...]
    sections: tuple[str, ...]
    page_reviewed: str


def load_sources(catalog_path: Path) -> list[Source]:
    """Load source entries from the project's YAML catalog."""
    with catalog_path.open("r", encoding="utf-8") as catalog_file:
        catalog = yaml.safe_load(catalog_file)

    if not isinstance(catalog, dict) or not isinstance(catalog.get("sources"), list):
        raise ValueError(f"The source catalog has no 'sources' list: {catalog_path}")

    sources = []
    for item in catalog["sources"]:
        if not isinstance(item, dict):
            raise ValueError("Each entry in the source catalog must be a mapping.")

        required_fields = ("id", "title", "url", "publisher", "source_type")
        missing_fields = [field for field in required_fields if not item.get(field)]
        if missing_fields:
            missing = ", ".join(missing_fields)
            raise ValueError(f"Source entry is missing required fields: {missing}")

        sources.append(
            Source(
                id=str(item["id"]),
                title=str(item["title"]),
                url=str(item["url"]),
                publisher=str(item["publisher"]),
                source_type=str(item["source_type"]),
                topics=tuple(item.get("topics", [])),
                sections=tuple(item.get("sections", [])),
                page_reviewed=str(item.get("page_reviewed", "")),
            )
        )

    return sources


def read_source_page(source: Source, client: httpx.Client | None = None) -> str:
    """Fetch a page and return its readable text, preserving section headings."""
    if client is None:
        with httpx.Client(
            follow_redirects=True,
            timeout=20.0,
            headers={"User-Agent": "ClinicalGuidelineEvidenceNavigator/0.1"},
        ) as page_client:
            return _read_page(source, page_client)

    return _read_page(source, client)


def _read_page(source: Source, client: httpx.Client) -> str:
    response = client.get(source.url)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    content = soup.find("main") or soup.find("article") or soup.body or soup

    for unwanted in content.select("script, style, nav, footer, header, form"):
        unwanted.decompose()

    text_blocks = []
    headings = {"h1", "h2", "h3", "h4", "h5", "h6"}
    for element in content.find_all([*headings, "p", "li"]):
        text = " ".join(element.stripped_strings)
        if text:
            if element.name in headings:
                text = f"## {text}"
            text_blocks.append(text)

    if not text_blocks:
        raise ValueError(f"No readable page text was found for source '{source.id}'.")

    return "\n\n".join(text_blocks)
