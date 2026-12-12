# Clinical Guideline Evidence Navigator

A small, clinician-facing evidence navigator for hospital discharge workflows. The project will retrieve passages from a curated set of official sources and present concise answers with links to the supporting material.

## Intended use

This project is for informational workflow support. It is not a clinical practice guideline and does not provide patient-specific diagnoses, prescriptions, or treatment recommendations. Answers must be supported by cited source passages; when the indexed sources do not provide sufficient evidence, the app should say: “Insufficient evidence in the indexed sources.”

The initial source collection is the [AHRQ Re-Engineered Discharge (RED) Toolkit](https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/index.html). Source sections, links, and dates will be recorded in the repository as the collection is added.

Some AHRQ pages may require browser verification when fetched by a script. If that happens, open the page in a browser and save it as HTML under `data/cache/` using the source ID as the filename (for example, `red_tool_3.html`). The local cache is ignored by Git; the repository keeps the source URLs and metadata, not downloaded page copies.

## Development status

The repository currently contains only the project foundation. Retrieval, answer generation, citation support checks, and the interface will be added in small, reviewable steps.

