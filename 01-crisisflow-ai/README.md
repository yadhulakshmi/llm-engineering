# CrisisFlow AI — Advanced AI Portfolio Project 02

The development milestone is frozen. Six Streamlit pages were verified offline and 97 tests passed in the previous run. Live UI extraction remains pending. Backend verification covered limited English and Malayalam cases. The English negation request failed, and 28 held-out cases remain unevaluated.

Disaster reports can mix English and Malayalam, omit affected-person counts and describe conflicting conditions. CrisisFlow AI turns synthetic reports into structured incident records with source quotations, uncertainty flags and pending human review. This research prototype cannot dispatch aid or make emergency decisions.

## Run locally

Use Python 3.12 and the project-local virtual environment. From the project directory in PowerShell:

```powershell
Set-Location .\01-crisisflow-ai
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m streamlit run application/app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

For an existing environment, skip creation. Open [the local workspace](http://127.0.0.1:8502). The configured server binds to loopback and disables usage telemetry. A Groq key is unnecessary for offline use. Download E5 separately using the instructions below or turn off similarity checks.

## Nine implemented techniques

Each linked directory contains a walkthrough and a runnable demo.

- [prompt engineering](01-prompt-engineering/README.md)
- [structured output](02-structured-output/README.md)
- [information extraction](03-information-extraction/README.md)
- [model routing](04-model-routing/README.md)
- [semantic caching](05-semantic-caching/README.md)
- [multilingual processing](06-multilingual-processing/README.md)
- [function calling](07-function-calling/README.md)
- [batch processing](08-batch-processing/README.md)
- [llm evaluation](09-llm-evaluation/README.md)

## Workspace

- **Overview** displays the current registry, model verification history, ledger and nine technique modules.
- **Incident Analysis** accepts English, Malayalam and mixed-script reports. Select a synthetic example, choose a model or automatic routing and press Analyze. Offline mode accepts only the ten exact development fixtures.
- **Batch Processing** previews CSV or JSONL, validates each row, runs sequential fixture processing and exports JSONL. The default limit is five rows and 1 MB.
- **Incident Registry** searches stored reports and filters by disaster and language. Review notes and decisions stay separate from cached extractions.
- **LLM Evaluation** shows fixture checks, historical live cases and E5 similarity separately.
- **AI Monitoring** displays budget, route, latency, token coverage, cache provenance, duplicates and sanitized failures.

## Offline screenshots

- [Overview](screenshots/overview.png) shows the processing flow and historical attempt count.
- [Incident analysis](screenshots/extraction.png) shows a synthetic flood report awaiting review.
- [Batch results](screenshots/batch-results.png) show four processed rows and two exact cache hits.
- [LLM evaluation](screenshots/LLM-Evaluation.png) shows fixture checks and local similarity scores.

## Architecture and technology

The pipeline normalizes each report, detects language and selects a route. An exact cache hit can reuse an extraction. Otherwise the provider returns structured data for schema and quotation checks. SQLite stores the result for human review. Local embeddings suggest duplicates without reusing their extractions.

```mermaid
flowchart LR
    UI[Streamlit] --> Input[Report or sequential batch]
    Input --> Route[Normalize and route]
    Route --> Cache[Exact cache]
    Cache -->|miss| Provider[Fixture or Groq]
    Provider --> Check[Pydantic and evidence]
    Cache -->|hit| Check
    Check --> Store[SQLite incident registry]
    E5[Local E5 similarity] --> Store
    Store --> Review[Human review]
    Ledger[Atomic request ledger] --> Provider
```

Python 3.12, Streamlit, Pandas, Pydantic v2, Groq SDK, HTTPX, SQLite, CPU PyTorch, Transformers, safetensors, NumPy, scikit-learn and pytest power the workspace. [Architecture](documentation/architecture.md)

## Project structure

- `application/` contains the entry point, pages and guarded workspace operations.
- `01-prompt-engineering/` through `09-llm-evaluation/` contain independent demonstrations listed below.
- `shared/` contains the pipeline, prompts, providers, storage, embeddings, batch and evaluation modules.
- `datasets/samples/` contains original synthetic data. `scripts/`, `tests/` and `documentation/` contain verification utilities, regression tests and assessments.
- `.streamlit/config.toml` configures the local interface. [GitHub readiness](documentation/github_readiness.md) lists proposed first-commit files and topics.

## Evaluation and limitations

Ten fixture regressions matched 49/49 labelled fields. The separate held-out set has 30 records, 29 distinct reports and 14 English, 10 Malayalam and 6 mixed-script examples. The live Malayalam case matched 6/8 fields and 7/7 evidence quotations. The English negation case returned HTTP 400 `json_validate_failed`. Two cases cannot establish model accuracy. Quotation matching cannot prove factual correctness. Semantic reuse is disabled and tool calling is mock-tested only. [Evaluation](documentation/evaluation.md) · [Dataset clearance](documentation/dataset_assessment.md)

Run `.venv\Scripts\python.exe scripts/check_environment.py` from the project directory. Live requests default to zero. See [architecture](documentation/architecture.md), [dataset](documentation/dataset_assessment.md), [models](documentation/model_assessment.md) and [plan](documentation/development_plan.md).

## Offline use

Run from the project directory in PowerShell. The JSON output marks hand-labelled examples as synthetic and leaves actual model and token usage null. The fixture provider only accepts the ten [synthetic examples](datasets/samples/synthetic_incidents.json).

```powershell
.venv\Scripts\python.exe -m scripts.analyze_incident --sample flood-ml
.venv\Scripts\python.exe 01-prompt-engineering\demo.py --sample injection
.venv\Scripts\python.exe 02-structured-output\demo.py
.venv\Scripts\python.exe 03-information-extraction\demo.py
.venv\Scripts\python.exe 04-model-routing\demo.py --sample flood-ml
.venv\Scripts\python.exe 05-semantic-caching\demo.py
.venv\Scripts\python.exe 06-multilingual-processing\demo.py
.venv\Scripts\python.exe 07-function-calling\demo.py
.venv\Scripts\python.exe 08-batch-processing\demo.py
.venv\Scripts\python.exe 09-llm-evaluation\demo.py
.venv\Scripts\python.exe -m pytest -q
```

Phase 3 adds bounded sequential CSV and JSONL processing, JSONL export and labelled evaluation. The batch demo accepts `--input` and `--output` paths. It uses exact development fixtures and a temporary database. See [evaluation results](documentation/evaluation.md) for the separate synthetic held-out cases, live observations and limitations. The ledger is at six of eight. Further live requests require separate approval.

The CLI routes automatically. Use `--model openai/gpt-oss-20b` for manual selection. Add `--persist` to store normalized reports and results in ignored incidents.sqlite3. Add `--embeddings` for local similarity and duplicate suggestions. Use `--bypass-cache` for comparisons. The numbered demos use temporary databases or no storage. Only exact matches can reuse extraction content.

Install pinned dependencies with `.venv\Scripts\python.exe -m pip install -r requirements.txt`. To reproduce the local model installation, set `$env:HF_HOME="$PWD\models\hf"` and `$env:HF_HUB_DISABLE_IMPLICIT_TOKEN="1"` in the current PowerShell session. Download only the required files using the command below. The service reads the local main snapshot and records its revision.

```powershell
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small',allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','model.safetensors'])"
```

## Historical live verification and safeguards

Keep this workspace offline with `MAX_LIVE_REQUESTS=0`. The private ledger stays in the development folder. A fresh database cannot reflect the six attempts already consumed and does not reset the eight-attempt allowance. The following historical procedures require separate approval before any provider access.

The default request budget is zero. The workspace requires explicit approval for each synthetic request. In Incident Analysis choose Live Groq, verify the displayed model and report, select the separately approved cumulative ceiling, confirm the checkbox and press Analyze. Only the next eligible verification case can run. The SQLite ledger reserves each attempt before sending. Verification uses manual selection with no retries, repair, fallback or cache reuse. The application never sends live batches. Keep credentials and runtime databases local.

If .env is absent, run `Copy-Item .env.example .env` and enter GROQ_API_KEY privately in that file. Process environment values take precedence. Leave MAX_LIVE_REQUESTS at zero while checking account access. Run `.venv\Scripts\python.exe -m scripts.analyze_incident --list-models` to request accessible candidate IDs. Confirm free-plan eligibility separately with the account owner.

The Phase 2 account listing returned both GPT-OSS candidates and Qwen. Phase 2.1 verified a minimal and a full synthetic English extraction on GPT-OSS 20B. Only after explicit approval, set MAX_LIVE_REQUESTS to the approved cumulative total of at most eight for CLI use. Use `.venv\Scripts\python.exe -m scripts.analyze_incident --sample flood-en --live --approved-free-plan`. The approval flag confirms the account and budget checks. Stop on rate limiting. The ignored phase1.sqlite3 ledger counts each attempt across CLI runs. Keep retries at zero for initial testing.

The CLI accepts `--report` or UTF-8 `--stdin` in place of a sample. Arbitrary extraction requires live mode and sends text to Groq. Use synthetic reports only for Phase 3. Never send HumAID records.
