from pathlib import Path

import httpx
import pytest

from clinical_guideline_evidence_navigator.ingestion import (
    Source,
    chunk_page,
    ingest_catalog,
    load_sources,
    read_source_page,
)
from clinical_guideline_evidence_navigator.ingestion.sources import SourceAccessError


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_sources_reads_curated_catalog() -> None:
    sources = load_sources(PROJECT_ROOT / "data" / "sources.yaml")

    assert [source.id for source in sources] == [
        "red_tool_3",
        "red_tool_3_continued",
        "red_tool_5",
        "red_tool_6",
    ]
    assert all(source.publisher == "Agency for Healthcare Research and Quality" for source in sources)
    assert all(source.page_reviewed == "2025-03" for source in sources)


def test_read_source_page_keeps_headings_and_removes_navigation() -> None:
    source = _example_source()
    page_html = """
        <html>
          <body>
            <nav>Navigation should not appear.</nav>
            <main>
              <h1>Discharge workflow</h1>
              <h2>Prepare the plan</h2>
              <p>Write a clear plan for the patient.</p>
              <ul><li>Confirm the follow-up appointment.</li></ul>
            </main>
            <footer>Footer text should not appear.</footer>
          </body>
        </html>
    """

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL(source.url)
        return httpx.Response(200, text=page_html)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        page_text = read_source_page(source, client)

    assert "## Discharge workflow" in page_text
    assert "## Prepare the plan" in page_text
    assert "Confirm the follow-up appointment." in page_text
    assert "Navigation should not appear." not in page_text
    assert "Footer text should not appear." not in page_text


def test_read_source_page_uses_local_html_cache(tmp_path: Path) -> None:
    source = _example_source()
    cache_path = tmp_path / f"{source.id}.html"
    cache_path.write_text(
        "<main><h1>Cached page</h1><p>Cached source content.</p></main>",
        encoding="utf-8",
    )

    def should_not_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError("A cached page should not trigger an HTTP request.")

    with httpx.Client(transport=httpx.MockTransport(should_not_request)) as client:
        page_text = read_source_page(source, client, cache_path)

    assert "## Cached page" in page_text
    assert "Cached source content." in page_text


def test_ingest_catalog_accepts_browser_htm_extension(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True)
    (data_dir / "sources.yaml").write_text(
        "sources:\n"
        "  - id: local_source\n"
        "    title: Local source\n"
        "    url: https://example.org/local\n"
        "    publisher: Example publisher\n"
        "    source_type: workflow_toolkit\n",
        encoding="utf-8",
    )
    (cache_dir / "local_source.htm").write_text(
        "<main><h1>Discharge preparation</h1><p>Prepare the plan.</p></main>",
        encoding="utf-8",
    )

    passages = ingest_catalog(data_dir / "sources.yaml")

    assert len(passages) == 1
    assert passages[0].section == "Discharge preparation"
    assert passages[0].text == "Prepare the plan."


def test_read_source_page_explains_browser_verification(tmp_path: Path) -> None:
    source = _example_source()
    cache_path = tmp_path / f"{source.id}.html"

    def challenge(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            202,
            headers={"x-amzn-waf-action": "challenge"},
            text="JavaScript is disabled",
        )

    with httpx.Client(transport=httpx.MockTransport(challenge)) as client:
        with pytest.raises(SourceAccessError, match="save it as HTML") as error:
            read_source_page(source, client, cache_path)

    assert str(cache_path) in str(error.value)


def test_chunk_page_preserves_citation_metadata_and_section() -> None:
    source = _example_source()
    page_text = "## Prepare the plan\n\nWrite a clear plan for the patient."

    passages = chunk_page(source, page_text)

    assert len(passages) == 1
    passage = passages[0]
    assert passage.passage_id == "example_source:0001"
    assert passage.source_id == source.id
    assert passage.source_title == source.title
    assert passage.source_url == source.url
    assert passage.source_publisher == source.publisher
    assert passage.page_reviewed == source.page_reviewed
    assert passage.section == "Prepare the plan"
    assert passage.text == "Write a clear plan for the patient."


def test_chunk_page_splits_long_text_with_overlap() -> None:
    source = _example_source()
    page_text = "## Follow-up\n\n" + "one two three four five six seven eight nine ten " * 4

    passages = chunk_page(source, page_text, max_characters=45, overlap_characters=10)

    assert len(passages) > 1
    assert all(len(passage.text) <= 45 for passage in passages)
    assert all(passage.section == "Follow-up" for passage in passages)
    assert all(passage.text[0] != " " and passage.text[-1] != " " for passage in passages)


@pytest.mark.parametrize(
    ("max_characters", "overlap_characters"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_chunk_page_rejects_invalid_chunk_sizes(
    max_characters: int,
    overlap_characters: int,
) -> None:
    with pytest.raises(ValueError):
        chunk_page(
            _example_source(),
            "Some source text.",
            max_characters=max_characters,
            overlap_characters=overlap_characters,
        )


def _example_source() -> Source:
    return Source(
        id="example_source",
        title="Example source page",
        url="https://example.org/workflow",
        publisher="Example publisher",
        source_type="workflow_toolkit",
        topics=("discharge preparation",),
        sections=("Prepare the plan",),
        page_reviewed="2025-03",
    )
