# Intended Use and Limitations

## Intended use

Clinical Guideline Evidence Navigator is an informational workflow support tool for questions about hospital discharge and care transitions. It retrieves passages from a small, curated set of Agency for Healthcare Research and Quality (AHRQ) Re-Engineered Discharge (RED) Toolkit pages and can summarize supported information with passage citations and source links.

The RED Toolkit is a workflow toolkit, not a clinical practice guideline. This project does not provide patient-specific diagnoses, prescriptions, treatment recommendations, or symptom triage. It is not validated for clinical decision-making and should not replace professional judgment, current institutional policy, or review of the original source.

Do not enter patient-identifying information or other protected health information.

## Indexed sources and dates

The initial index covers selected sections about discharge preparation, communication and teach-back, pending test results, postdischarge follow-up, and implementation monitoring. It does not index every AHRQ resource or every section of the RED Toolkit.

The repository catalog records each selected page with `page_reviewed: 2025-03` and `cataloged_on: 2026-12-11`. These are the dates recorded in [`data/sources.yaml`](../data/sources.yaml); check the linked AHRQ pages for current content before relying on a workflow detail.

| Catalog ID | AHRQ page | Selected topics |
| --- | --- | --- |
| `red_tool_3` | [Tool 3: How To Deliver the Re-Engineered Discharge at Your Hospital](https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/redtool3.html) | Discharge preparation, educator responsibilities, care-team communication |
| `red_tool_3_continued` | [Tool 3 Continued](https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/redtool3a.html) | Teach-back, pending test results, appointments, discharge-summary transmission |
| `red_tool_5` | [Tool 5: How To Conduct a Postdischarge Followup Phone Call](https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/redtool5.html) | Call preparation, follow-up communication, documentation |
| `red_tool_6` | [Tool 6: How To Monitor RED Implementation and Outcomes](https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/redtool6.html) | Implementation and outcome monitoring |

The catalog also links to the [AHRQ RED Toolkit landing page](https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/index.html). Downloaded page copies, when needed for local evaluation, are kept in the ignored `data/cache/` directory and are not part of the committed source catalog.

## Grounding and citations

The answer flow gives the language model retrieved passages, requires passage IDs for generated claims, checks numeric details and claim support, and displays citations with source links and excerpts. Unsupported claims are omitted when other claims pass the checks. If no claim remains supported, the app abstains.

A citation helps users trace an answer to its source; its presence alone does not prove that every claim is supported. The support checks can miss errors or reject correct claims. Review the cited passage and the original AHRQ page for important workflow decisions.

## When the app abstains

The app returns **“Insufficient evidence in the indexed sources”** when, for example:

- The question is outside the workflow-support scope, including a request for patient-specific diagnosis, medication, treatment, or triage advice.
- Retrieval finds no passage above the configured relevance cutoff.
- The generator provides no usable answer, a claim lacks a valid citation, or the cited passages do not support the claim.
- A numeric detail is absent from the cited text, or a claim says information is absent without an explicit statement in the cited source.
- A generated claim drops a relevant source qualifier, such as limiting caregiver support to “in some cases.”
- The local model is unavailable for the scope, generation, or support checks.

When an answer contains multiple claims, claims that fail support checks are removed. The app abstains if no supported claim remains. An abstention means the indexed passages did not support an answer through the current checks; it does not establish that no relevant guidance exists elsewhere.

## Technical limitations

- The source collection is small and specific to the RED Toolkit. Retrieval may miss relevant passages, especially for unfamiliar wording or topics outside the catalog.
- Retrieval cutoffs and evaluation questions are based on a small hand-labeled set. Their results do not establish clinical accuracy or performance across other hospitals, workflows, or patient populations.
- Local language models can produce unsupported summaries or miss meaningful qualifiers. Automated checks reduce some errors but do not guarantee correctness.
- The default answer and embedding providers use a local Ollama server. Configure Ollama to use local models; do not use cloud model names for sensitive work.
- Source pages and local cached copies can change or become stale. Catalog dates describe the repository metadata and do not guarantee that cached page text is current; verify current information on the official AHRQ pages.
