# Clinical Guideline Evidence Navigator

A local, clinician-facing evidence navigator for hospital discharge workflows. It retrieves passages from a curated set of AHRQ Re-Engineered Discharge (RED) Toolkit pages and returns concise answers with citations to the supporting text.

The RED Toolkit is a workflow toolkit, not a clinical practice guideline. This project is informational workflow support only; it does not provide patient-specific diagnoses, prescriptions, treatment recommendations, or symptom triage. Do not enter patient-identifying information. Read [Intended Use and Limitations](docs/intended-use-and-limitations.md) before using the demo.

## Demo

![Streamlit interface for the Clinical Guideline Evidence Navigator](docs/images/streamlit-demo.png)

## Architecture

```mermaid
flowchart LR
    Sources[Curated AHRQ source catalog] --> Ingest[Load pages and chunk by section]
    Ingest --> Passages[Evidence passages with source metadata]
    User[Workflow question] --> UI[Streamlit]
    UI --> API[FastAPI query endpoint]
    Passages --> Search[TF-IDF retrieval]
    API --> Scope[Ollama scope check]
    Scope --> Search
    Search --> Generate[Ollama answer generation]
    Generate --> Checks[Claim, citation, number, and qualifier checks]
    Checks --> Output[Grounded answer and citations, or abstention]
    Output --> UI
    Passages --> Eval[Retrieval evaluation: TF-IDF, embeddings, hybrid]
```

The interactive app currently uses TF-IDF retrieval with targeted query expansion. The evaluation script also compares local embeddings and hybrid reciprocal rank fusion. Each answer claim must cite retrieved evidence; unsupported claims are removed, and the app abstains if no supported claim remains.

## Quick start on Windows

Use Python 3.12 and PowerShell from the repository root:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[app,dev]"
```

Install and start Ollama, then download the default local models:

```powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

The app uses `qwen3:8b` for scope and answer checks. Retrieval evaluation uses `nomic-embed-text`. Neither requires an API key. Keep Ollama configured for local models; do not use cloud model names for sensitive work.

The source loader uses cached HTML when available and otherwise fetches the AHRQ pages. If a page returns 403, save it from your browser under `data/cache/` using its catalog ID, for example `red_tool_3.html`. The loader also accepts `.htm`. The cache is ignored by Git; source URLs and metadata are in [`data/sources.yaml`](data/sources.yaml).

Start the API in one terminal:

```powershell
uvicorn clinical_guideline_evidence_navigator.api.main:app --reload
```

Start Streamlit in a second terminal:

```powershell
streamlit run app/main.py
```

Open `http://localhost:8501`. The API's interactive documentation is at `http://127.0.0.1:8000/docs`. Set `NAVIGATOR_API_URL` if the API uses a different local address.

## Questions to try

Supported workflow questions should return an answer with cited excerpts and links:

- How can we check that someone knows what to do once they get home?
- If a lab result is not back by discharge, what should happen next?
- When should the patient's primary care clinician receive the discharge summary?

This out-of-scope question should abstain:

- Which billing code should a hospital use for RED follow-up calls?

When evidence is weak, unsupported, or outside the indexed sources, the app returns **“Insufficient evidence in the indexed sources.”** A citation helps trace an answer but does not by itself prove that the cited passage supports every claim; review the passage for important workflow decisions.

## Evaluation

Run the retrieval comparison, the Ollama answer-flow evaluation, and the unit tests from the project root:

```powershell
python -m eval.retrieval_eval
python -m eval.generation_eval
python -m pytest
```

On the current small, hand-labeled evaluation set, expected-section Recall@3 was **1.000** for TF-IDF, Ollama embeddings, and hybrid retrieval. This means retrieval found a passage from an expected source and section within the top three results for each answerable evaluation question. The answer-flow evaluation passed **4/4 positive controls**, **6/6 hard negatives**, and **1/1 qualifier regression**. These results guide development; they do not establish clinical accuracy or performance on other workflows.

## Source catalog and documentation

The initial collection indexes selected sections from AHRQ RED Toolkit Tools 3, 3 Continued, 5, and 6. The source catalog records each page's URL, selected topics, and dates. See [Intended Use and Limitations](docs/intended-use-and-limitations.md) for source dates, intended audience, abstention behavior, and known limits.
