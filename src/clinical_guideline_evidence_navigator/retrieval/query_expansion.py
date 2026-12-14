"""Add source vocabulary for common discharge workflow phrasings."""

import re


_CALL_PREPARATION_TERMS = (
    "Review Health History and Discharge Plans discharge summary AHCP "
    "discharge educator notes"
)


def expand_query(query: str) -> str:
    """Add RED Toolkit terms when a question asks how to prepare for a follow-up call."""
    words = re.findall(r"[a-z0-9]+", query.casefold())
    word_set = set(words)
    asks_about_a_call = bool(word_set & {"call", "calls", "phone"})
    mentions_postdischarge = "postdischarge" in word_set or any(
        {transition, "discharge"}.issubset(word_set)
        for transition in ("post", "after", "following")
    )
    asks_about_preparation = bool(
        word_set & {"review", "prepare", "preparation", "before"}
    )

    if asks_about_a_call and mentions_postdischarge and asks_about_preparation:
        return f"{query} {_CALL_PREPARATION_TERMS}"
    return query
