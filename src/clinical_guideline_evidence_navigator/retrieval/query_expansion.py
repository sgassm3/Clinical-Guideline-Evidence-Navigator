"""Add source vocabulary for common discharge workflow phrasings."""

import re


_CALL_PREPARATION_TERMS = (
    "Review Health History and Discharge Plans discharge summary AHCP "
    "discharge educator notes"
)
_TEACH_BACK_TERMS = (
    "Assess the Degree of Patient Understanding Teach-Back explain information "
    "back in own words discharge plan AHCP"
)
_PENDING_RESULTS_TERMS = (
    "Follow Up on Test or Lab Results That Are Pending at Discharge pending tests "
    "lab results date expected who will follow up patient AHCP"
)


def expand_query(query: str) -> str:
    """Add relevant RED Toolkit vocabulary for a few common workflow phrasings."""
    words = re.findall(r"[a-z0-9]+", query.casefold())
    word_set = set(words)
    added_terms = []

    asks_about_a_call = bool(word_set & {"call", "calls", "phone"})
    mentions_postdischarge = "postdischarge" in word_set or any(
        {transition, "discharge"}.issubset(word_set)
        for transition in ("post", "after", "following")
    )
    asks_about_preparation = bool(
        word_set & {"review", "prepare", "preparation", "before"}
    )

    if asks_about_a_call and mentions_postdischarge and asks_about_preparation:
        added_terms.append(_CALL_PREPARATION_TERMS)

    asks_about_understanding = bool(
        word_set & {"know", "knows", "understand", "understands", "understanding"}
    )
    mentions_home_or_discharge = bool(word_set & {"home", "discharge"})
    mentions_what_to_do = bool(word_set & {"do", "instructions", "plan"})
    if asks_about_understanding and mentions_home_or_discharge and mentions_what_to_do:
        added_terms.append(_TEACH_BACK_TERMS)

    mentions_test_results = bool(word_set & {"lab", "labs", "test", "tests", "result", "results"})
    mentions_result_timing = bool(word_set & {"pending", "back", "available", "ready"})
    if "discharge" in word_set and mentions_test_results and mentions_result_timing:
        added_terms.append(_PENDING_RESULTS_TERMS)

    if not added_terms:
        return query
    return f"{query} {' '.join(added_terms)}"
