# ResumeFit

A Streamlit resume-to-job-description matcher. It accepts pasted text or PDF, TXT, and Markdown files, then returns a repeatable ATS-style score, a weighted breakdown, matched and missing skills, role-alignment warnings, and actionable suggestions.

## How it works

- The local scoring engine uses fixed weights: skills 45%, relevant experience 25%, project alignment 20%, and resume structure 10%.
- A built-in skill catalog and deterministic text rules produce the same score for the same inputs. No LLM output can set or change the score.
- Local TF-IDF retrieval selects resume and job-description passages as RAG context. Groq is optional and can only enrich suggestions using that context.
- Instruction-like lines are filtered from scoring and retrieved context. This is a defense-in-depth heuristic, not a guarantee against every adversarial document.
- PDF parsing extracts embedded text only. Scanned PDFs need OCR before upload.

This is a screening aid, not a hiring decision tool. Scores are heuristic and can miss skills outside the included catalog. Review the evidence and suggestions; do not treat a low score as proof that a candidate is unqualified.

## End-to-end project workflow

1. The user supplies a resume by uploading a PDF, TXT, or Markdown file, or by pasting readable resume text. The user also pastes a job description.
2. The input layer enforces the 20 MB file limit. PDF text is extracted with `pypdf`; text files are decoded as UTF-8. Password-protected, unreadable, scanned-without-OCR, empty, and oversized inputs produce clear errors.
3. Before analysis, instruction-like lines are filtered from both documents. Document content is treated as untrusted data and cannot change the scoring rules.
4. The deterministic scoring engine extracts skills from a built-in catalog, compares resume and JD terms, checks role alignment, and calculates four category scores. The overall score is the weighted sum: skills 45%, experience 25%, projects 20%, and structure 10%.
5. Local RAG uses TF-IDF and cosine similarity to retrieve relevant passages from the resume and JD. The retrieved excerpts are displayed for inspection and included in the JSON result.
6. Without a Groq key, the app returns deterministic rule-based suggestions. If Groq is configured and enabled, only the retrieved evidence and scoring findings are sent to the Groq API to enrich suggestions. The model response is validated and can never set or modify the ATS score.
7. The result view displays the score, breakdown, skill matches and gaps, role warning, and suggestions. The user can inspect or download the structured JSON. Candidate files are not written to project storage by the app.

### File-wise workflow diagram

```mermaid
flowchart TD
	User["User: Resume PDF / TXT / Markdown / pasted text + Job Description"] --> App["app.py: Streamlit input and request orchestration"]
	App --> Parse["app.py: Extract PDF text with pypdf or decode UTF-8 text"]
	Parse --> Core["resume_scorer/core.py: Deterministic ATS scoring"]
	Core --> Safety["resume_scorer/safety.py: Filter instruction-like lines"]
	Safety --> Score["resume_scorer/core.py: Skills, experience, projects, structure, role alignment"]
	Score --> Retrieval["resume_scorer/rag.py: 650-character chunks, TF-IDF vectors, cosine ranking"]
	Retrieval --> SafeEvidence["resume_scorer/safety.py: Sanitize retrieved excerpts"]
	Score --> HasKey{"Groq key configured and enrichment enabled?"}
	SafeEvidence --> HasKey
	Secrets[".env or Streamlit secrets"] --> HasKey
	HasKey -->|Yes| LLM["resume_scorer/llm.py: Groq llama-3.3-70b-versatile"]
	LLM --> Validate["resume_scorer/llm.py: Validate JSON suggestions; reject score claims"]
	Validate --> Output["app.py: Streamlit results + downloadable resume_score.json"]
	HasKey -->|No| Output
	Tests["tests/test_scorer.py and tests/test_rag.py"] -. Verify scoring and retrieval safety .-> Core
	Tests -. Verify retrieval safety .-> Retrieval
```

## Technology used

- Python 3.10+ for the application and scoring logic.
- Streamlit for the interactive web interface and downloadable result.
- `pypdf` for extracting text from PDFs.
- scikit-learn `TfidfVectorizer` and cosine similarity for local retrieval-augmented generation context.
- Groq Python SDK for optional LLM-based suggestion enrichment.
- Python `unittest` for deterministic scoring, invalid-input, and prompt-injection-filter tests.
- Streamlit Community Cloud for the documented hosting target; deployment requires a GitHub repository and access to a Streamlit account.

## LLM and RAG details

### LLM

- Provider: Groq API, called through the Groq Python SDK.
- Model: `llama-3.3-70b-versatile`.
- Generation settings: temperature `0`, maximum `500` tokens, and JSON-object response mode.
- Purpose: optionally enrich the deterministic local suggestions with evidence-grounded recommendations. The LLM does not calculate or modify the ATS score.
- If the key is missing, the Groq call is skipped and the deterministic local suggestions are used.

### Retrieval and vector representation

- Retrieval library: scikit-learn `TfidfVectorizer`.
- The app does not use a pretrained embedding model, dense neural embeddings, a hosted embedding API, or a vector database. It creates sparse TF-IDF feature vectors locally from the current resume/JD chunks and query.
- Vectorizer settings: English stop-word removal and unigram-plus-bigram features (`ngram_range=(1, 2)`).
- Ranking: cosine similarity between the query vector and each chunk vector. The highest-ranked six non-empty, sanitized excerpts are returned by default.

### Chunking

- Resume and JD are chunked separately and retain their source labels (`resume` or `job_description`).
- Lines are accumulated into paragraph-like chunks up to approximately 650 characters. If an individual chunk is longer than 650 characters, it is split into fixed 650-character slices.
- Chunks do not overlap. This is character-based chunking, not token-based chunking.
- Instruction-like lines are removed from retrieved excerpts before they are returned as evidence for display or sent to Groq.

## Project structure

- `app.py`: Streamlit UI, input validation, PDF extraction, and request orchestration.
- `resume_scorer/core.py`: deterministic ATS scoring, skill extraction, role detection, and suggestions.
- `resume_scorer/safety.py`: shared filter for instruction-like document lines.
- `resume_scorer/rag.py`: local TF-IDF evidence retrieval.
- `resume_scorer/llm.py`: optional Groq suggestion enrichment and output validation.
- `tests/`: scoring and retrieval safety tests.
- `requirements.txt`: runtime dependencies.
- `.streamlit/config.toml`: Streamlit theme and upload configuration.
- `.env.example`: placeholder showing the optional Groq environment variable; do not put real credentials in this example file.

## Run locally

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app runs without a Groq key and uses local suggestions. For local use, add your rotated key to the ignored `.env` file:

```dotenv
GROQ_API_KEY=your_rotated_groq_api_key_here
```

The app loads `.env` on startup. You can also set `GROQ_API_KEY` in the environment or use `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

When Groq is enabled, retrieved resume and JD excerpts are sent to the Groq API. Configure the key only if that data transfer is acceptable for your use case. Never commit the key or `secrets.toml`.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the entry point.
3. Add `GROQ_API_KEY` in the app's Secrets settings if you want Groq suggestions. Leave it unset for local-only suggestions.
4. Deploy. Streamlit installs the dependencies from `requirements.txt`.

The workspace is deployment-ready, but a live Community Cloud deployment requires a GitHub repository and access to the user's Streamlit account. No credentials are stored in this project.