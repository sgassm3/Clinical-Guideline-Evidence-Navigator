"""Streamlit interface for the local Clinical Guideline Evidence Navigator."""

import os

import httpx
import streamlit as st


API_URL = os.getenv("NAVIGATOR_API_URL", "http://127.0.0.1:8000").rstrip("/")


def main() -> None:
    st.set_page_config(
        page_title="Clinical Guideline Evidence Navigator",
        page_icon="📄",
        layout="centered",
    )
    st.title("Clinical Guideline Evidence Navigator")
    st.write(
        "Ask a general question about hospital discharge workflows and review the "
        "supporting passages from the indexed sources."
    )
    st.warning(
        "Workflow information only. Do not enter patient-identifying information or "
        "ask for patient-specific diagnosis or treatment advice."
    )

    with st.form("query_form"):
        question = st.text_area(
            "Your question",
            placeholder=(
                "For example: How many hours after discharge should the summary be sent?"
            ),
            height=100,
        )
        submitted = st.form_submit_button("Search the evidence", type="primary")

    if "query_result" not in st.session_state:
        st.session_state.query_result = None

    if submitted:
        if not question.strip():
            st.session_state.query_result = None
            st.error("Enter a workflow question to search the evidence.")
        else:
            with st.spinner("Checking the indexed evidence..."):
                try:
                    response = httpx.post(
                        f"{API_URL}/query",
                        json={"question": question.strip()},
                        timeout=180.0,
                    )
                    if response.is_error:
                        st.session_state.query_result = None
                        st.error(_api_error_message(response))
                    else:
                        st.session_state.query_result = response.json()
                except httpx.RequestError:
                    st.session_state.query_result = None
                    st.error(
                        "Could not reach the local API. Start it in another terminal with "
                        "`uvicorn clinical_guideline_evidence_navigator.api.main:app --reload`."
                    )
                except ValueError:
                    st.session_state.query_result = None
                    st.error("The API returned a response that could not be read as JSON.")

    result = st.session_state.query_result
    if result is not None:
        st.divider()
        if result.get("abstained"):
            st.info(result.get("answer", "Insufficient evidence in the indexed sources"))
        else:
            st.subheader("Answer")
            st.write(result.get("answer", ""))

        citations = result.get("citations", [])
        if citations:
            st.subheader("Supporting passages")
            for number, citation in enumerate(citations, start=1):
                title = citation.get("source_title", "Source")
                section = citation.get("section", "")
                with st.expander(f"[{number}] {title} — {section}"):
                    st.caption(
                        f"Passage: {citation.get('passage_id', 'unknown')} · "
                        f"Page reviewed: {citation.get('page_reviewed') or 'not listed'}"
                    )
                    st.markdown(f"[Open source page]({citation.get('source_url', '')})")
                    st.text(citation.get("excerpt", ""))

    st.caption(f"Local API: {API_URL} · For informational workflow support only.")


def _api_error_message(response: httpx.Response) -> str:
    """Show a useful API error without exposing a traceback in the page."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None

    if detail:
        return f"The API returned an error ({response.status_code}): {detail}"
    return f"The API returned an error ({response.status_code})."


if __name__ == "__main__":
    main()
