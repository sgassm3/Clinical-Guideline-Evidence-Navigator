# Clinical Guideline Evidence Navigator

A small, clinician-facing evidence navigator for hospital discharge workflows. The project will retrieve passages from a curated set of official sources and present concise answers with links to the supporting material.

## Intended use

This project is for informational workflow support. It is not a clinical practice guideline and does not provide patient-specific diagnoses, prescriptions, or treatment recommendations. Answers must be supported by cited source passages; when the indexed sources do not provide sufficient evidence, the app should say: “Insufficient evidence in the indexed sources.”

Do not enter patient-identifying information. The default provider sends the question and retrieved source passages to a local Ollama server for answer generation, scope classification, and claim support checks.

The initial source collection is the [AHRQ Re-Engineered Discharge (RED) Toolkit](https://www.ahrq.gov/patient-safety/settings/hospital/red/toolkit/index.html). Source sections, links, and dates will be recorded in the repository as the collection is added.

Some AHRQ pages may require browser verification when fetched by a script. If that happens, open the page in a browser and save it as HTML under `data/cache/` using the source ID as the filename (for example, `red_tool_3.html`). The local cache is ignored by Git; the repository keeps the source URLs and metadata, not downloaded page copies.

## Development status

The repository now includes source ingestion, TF-IDF retrieval, a small retrieval evaluation set, and the testable answer-generation flow. The API and user interface are still to come.

## Local model setup

Install Ollama, then download the default model once:

```powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

The answer provider uses `http://localhost:11434` and does not need an API key. Set `OLLAMA_MODEL` to choose another answer model already installed locally. The retrieval evaluation also uses the local `nomic-embed-text` model; set `OLLAMA_EMBEDDING_MODEL` to choose another compatible embedding model. Avoid model names ending in `:cloud`; to disable Ollama cloud features entirely, set `OLLAMA_NO_CLOUD=1` for the Ollama server and restart it.

Run the retrieval comparison after downloading both models:

```powershell
python -m eval.retrieval_eval
```

It reports TF-IDF, embedding, and hybrid reciprocal rank fusion results separately. The hybrid retriever combines rank positions using reciprocal rank fusion, so it does not directly mix the lexical and embedding score scales. Each retriever gets its own suggested cutoff; do not compare those cutoff values as if they were on the same scale.

Run the hard-negative answer-flow evaluation with Ollama running:

```powershell
python -m eval.generation_eval
```

This sends the questions marked `hard_negative` and `positive_control` through the current TF-IDF cutoff, scope check, answer generator, and citation-support verifier. Hard negatives should abstain; positive controls should return an answer citing an expected source. It reports unavailable model checks as inconclusive rather than counting them as successful abstentions.

## Ask a question from the command line

With the project installed and Ollama running, ask one general workflow question:

```powershell
python -m clinical_guideline_evidence_navigator "What should be covered during discharge teaching?"
```

The command reads pages from `data/cache/` when available, retrieves supporting passages, and prints the answer with source links and cited excerpts. It may try to fetch catalog pages that are not cached. Do not include patient-identifying information.

## Run the API locally

Refresh the editable installation after adding the API dependencies:

```powershell
python -m pip install -e .
```

With Ollama running, start the API from the project root:

```powershell
uvicorn clinical_guideline_evidence_navigator.api.main:app --reload
```

Send a request from PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -ContentType "application/json" -Body '{"question":"How can staff check a patient's understanding of the discharge plan?"}'
```

The JSON response includes the answer, citation excerpts, and abstention status. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Run the Streamlit interface

Install the optional interface dependency:

```powershell
python -m pip install -e ".[app]"
```

Keep the API running in one terminal, then start the interface from the project root in another:

```powershell
streamlit run app/main.py
```

The page sends questions to the local API and displays the answer, source links, exact excerpts, or the abstention message. Set `NAVIGATOR_API_URL` if the API is running at a different local address.

The OpenAI adapter remains an optional alternative. It is excluded from normal installs; enabling it requires the `openai` extra and an API key, and API usage may incur separate charges.

