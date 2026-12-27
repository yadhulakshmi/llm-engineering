# GitHub readiness

## Suggested repository description

A Streamlit workspace for English and Malayalam disaster-report extraction, evidence review, local multilingual similarity and reproducible LLM evaluation with synthetic data.

## Suggested topics

`llm-engineering`, `streamlit`, `groq`, `pydantic`, `multilingual-nlp`, `malayalam`, `disaster-management`, `structured-output`, `llm-evaluation`, `sqlite`, `semantic-similarity`

## First commit candidates

Review these paths individually before staging.

- `README.md`, `.gitignore`, `.env.example`, `requirements.txt`, `.streamlit/config.toml`
- `application/app.py`, `application/pages.py`, `application/workspace.py`
- Each of the nine numbered technique directories, containing only its README and demo
- Python source under `shared/`, `scripts/` and `tests/`
- Markdown under `documentation/`
- `datasets/samples/synthetic_incidents.json`, `datasets/samples/embedding_pairs.json`, `datasets/samples/evaluation_incidents.jsonl`
- Reviewed synthetic screenshots under `screenshots/`

Keep the environment, local credentials, request ledger, incident registry, package caches, embedding weights, browser profiles and exports private. Do not stage raw social media records. Recheck the staged file list and credential scan before publication.

The repository owner must select a project license before public distribution. The model card lists MIT for multilingual E5-small, which is downloaded separately. No model weights are bundled. HumAID use remains on hold. [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small)
