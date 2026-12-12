"""Read the source catalog and fetch the pages listed in it."""

from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml
from bs4 import BeautifulSoup

SOURCE_USER_AGENT = "Mozilla/5.0 (compatible; ClinicalGuidelineEvidenceNavigator/0.1)"


class SourceAccessError(RuntimeError):
    """A source page could not be read from the network or local cache."""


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


def read_source_page(
    source: Source,
    client: httpx.Client | None = None,
    cache_path: Path | None = None,
) -> str:
    """Read a cached page or fetch it, then return its readable text."""
    if cache_path is not None and cache_path.is_file():
        html = cache_path.read_text(encoding="utf-8", errors="replace")
        return _extract_page_text(source, html)

    if client is None:
        with httpx.Client(
            follow_redirects=True,
            timeout=20.0,
            headers={"User-Agent": SOURCE_USER_AGENT},
        ) as page_client:
            return _read_page(source, page_client, cache_path)

    return _read_page(source, client, cache_path)


def _read_page(source: Source, client: httpx.Client, cache_path: Path | None) -> str:
    try:
        response = client.get(source.url)
    except httpx.RequestError as error:
        raise SourceAccessError(f"Could not fetch {source.url}: {error}") from error

    if response.status_code == 202 and response.headers.get("x-amzn-waf-action") == "challenge":
        raise _browser_download_message(source, cache_path)
    if response.status_code == 403:
        raise _browser_download_message(source, cache_path)

    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise SourceAccessError(
            f"AHRQ returned HTTP {response.status_code} for {source.url}."
        ) from error

    return _extract_page_text(source, response.text)


def _browser_download_message(source: Source, cache_path: Path | None) -> SourceAccessError:
    expected_path = cache_path or Path("data") / "cache" / f"{source.id}.html"
    return SourceAccessError(
        "AHRQ requires browser verification for this page. Open the official URL in a "
        f"browser and save it as HTML to '{expected_path}', then rerun ingestion. URL: {source.url}"
    )


def _extract_page_text(source: Source, html: str) -> str:
    """Extract readable content from a page already fetched or saved locally."""
    soup = BeautifulSoup(html, "html.parser")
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
        raise SourceAccessError(
            f"No readable content was found for '{source.id}'. The saved page may be an "
            "AHRQ browser verification screen; save the actual toolkit page as HTML."
        )

    return "\n\n".join(text_blocks)
