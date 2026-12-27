# LLM Engineering

[**CrisisFlow AI — Advanced AI Portfolio Project 02**](01-crisisflow-ai/README.md) explores multilingual disaster report extraction and human review with synthetic data.

Start in `01-crisisflow-ai/` and use offline fixtures. The historical inference ledger stands at six of eight attempts. A fresh copy does not reset that allowance.

[Core concepts](#core-concepts) · [Nine techniques](#nine-implemented-techniques) · [Choosing techniques](#choosing-techniques) · [CrisisFlow AI](#crisisflow-ai) · [Results](#evaluation-results) · [Getting started](#getting-started)

## Introduction to LLM engineering

LLM engineering connects language models to software that can check their work. Consider “The bridge is open, but the road beyond it is blocked.” A useful application must preserve which structure is blocked, show the supporting words and give a reviewer a way to correct the record.

The next sections describe general design choices. The [project walkthrough](#crisisflow-ai) shows which choices CrisisFlow implements and what the evidence supports.

### What are large language models?

A large language model learns patterns in text by adjusting many numerical parameters during training. A generative model can use those patterns to estimate which token might follow a sequence. Repeating that prediction produces a response. The training objective rewards plausible continuations, so a fluent answer can still be wrong.

### Why use LLMs?

People describe the same event in many ways. A model can interpret varied phrasing, summarize a long account or extract fields from a report without a separate rule for each wording. Use ordinary code for tasks with precise answers, such as counting database rows or enforcing a limit. The two approaches work together when a model interprets a question and software computes the answer.

## Core concepts

| Concept | What it means for an application |
| --- | --- |
| Tokenization | A tokenizer maps text to IDs for pieces such as words, fragments and punctuation. The same message can occupy different token counts across languages and models. |
| Embeddings | A vector represents features of a token or passage. Comparing passage vectors can surface related text, even when the wording differs. |
| Transformers | These networks stack attention and feed-forward layers to build representations that depend on surrounding tokens. |
| Attention | Each position weights information from other permitted positions. In a causal decoder, a token can attend to earlier tokens and itself. |
| Context windows | The model has a finite token budget for the conversation, instructions, evidence and generated response. Reserve room for output when selecting input. |
| Inference | A trained model processes a request. A decoder repeatedly selects a next token until a stopping condition or output limit is reached. |
| Structured generation | A schema describes allowed keys, types and values. Some providers constrain generation to that shape. Application validation still checks the returned data. |

## How LLM applications work

A typical application separates instructions from input, asks for a result and decides what to do with it. A failed check can lead to a review queue rather than an automatic retry.

```mermaid
flowchart LR
    Input[User input] --> Context[Assemble instructions and evidence]
    Context --> Model[Model inference]
    Model --> Check{Result passes checks?}
    Check -->|Yes| Output[Return result]
    Check -->|No| Review[Flag for review]
```

### Engineering challenges

| Challenge | Practical response |
| --- | --- |
| Hallucinations | Ask for source evidence and allow unknown values. Check whether the evidence supports the claim in context. |
| Latency | Measure model time separately from retrieval and validation. Distinguish a cold model load from a repeated request. |
| Cost | Track input and output tokens, retries and cache hits. Set an explicit request budget. |
| Reliability | Test malformed responses, missing fields and provider failures. Count unsuccessful requests in end-to-end results. |
| Multilingual processing | Evaluate each language and mixed-script inputs separately. Inspect spelling variants, inflection and negation. |
| Security | Treat documents as untrusted input. Validate tool arguments, restrict permissions and keep credentials out of prompts and logs. |

## Nine implemented techniques

Each guide explains a runnable example. The code links point to the shared implementation behind the demo.

| Technique and navigation | When to use it | Advantage in CrisisFlow | Limitation |
| --- | --- | --- | --- |
| **Prompt Engineering** · [Guide](01-crisisflow-ai/01-prompt-engineering/README.md) · [Demo](01-crisisflow-ai/01-prompt-engineering/demo.py) · [Code](01-crisisflow-ai/shared/prompts/extraction.py) | Set task boundaries for untrusted text, such as a report containing commands. | Versioned instructions separate the task from the report. | Instructions alone cannot prevent injection. |
| **Structured Output** · [Guide](01-crisisflow-ai/02-structured-output/README.md) · [Demo](01-crisisflow-ai/02-structured-output/demo.py) · [Code](01-crisisflow-ai/shared/schemas.py) | Feed a typed record into a registry. | Required keys and nullable unknowns make missing values explicit. | A valid record can still contain false facts. |
| **Information Extraction** · [Guide](01-crisisflow-ai/03-information-extraction/README.md) · [Demo](01-crisisflow-ai/03-information-extraction/demo.py) · [Code](01-crisisflow-ai/shared/evidence.py) | Turn a flood narrative into a count, location and evidence. | Reviewers can trace fields to source quotations. | Matching words can miss negation or attribution. |
| **Model Routing** · [Guide](01-crisisflow-ai/04-model-routing/README.md) · [Demo](01-crisisflow-ai/04-model-routing/demo.py) · [Code](01-crisisflow-ai/shared/routing.py) | Choose a model for routine or ambiguous reports. | Rules make selection reasons inspectable. | Script and length are imperfect proxies for difficulty. |
| **Semantic Caching** · [Guide](01-crisisflow-ai/05-semantic-caching/README.md) · [Demo](01-crisisflow-ai/05-semantic-caching/demo.py) · [Code](01-crisisflow-ai/shared/storage.py) | Find possible duplicates among paraphrases. | Local similarity helps prioritize review. Exact hits can save calls. | Non-exact reuse is disabled. Similar reports can disagree on counts. |
| **Multilingual Processing** · [Guide](01-crisisflow-ai/06-multilingual-processing/README.md) · [Demo](01-crisisflow-ai/06-multilingual-processing/demo.py) · [Code](01-crisisflow-ai/shared/normalization.py) | Compare English, Malayalam and mixed-script reports. | Script hints guide routing and multilingual vectors support comparison. | Script alone cannot identify every language. Live coverage is partial. |
| **Function Calling** · [Guide](01-crisisflow-ai/07-function-calling/README.md) · [Demo](01-crisisflow-ai/07-function-calling/demo.py) · [Code](01-crisisflow-ai/shared/tools.py) | Answer a question about incident totals. | An allowlisted read-only query supplies actual counts. | The statistics tool uses mocked responses only. |
| **Batch Processing** · [Guide](01-crisisflow-ai/08-batch-processing/README.md) · [Demo](01-crisisflow-ai/08-batch-processing/demo.py) · [Code](01-crisisflow-ai/shared/batch.py) | Process a small CSV or JSONL intake. | Sequential processing isolates invalid rows and preserves review status. | The default limit is five rows. Live UI batches are unavailable. |
| **LLM Evaluation** · [Guide](01-crisisflow-ai/09-llm-evaluation/README.md) · [Demo](01-crisisflow-ai/09-llm-evaluation/demo.py) · [Code](01-crisisflow-ai/shared/evaluation.py) | Check a prompt or schema change against labelled examples. | Field-level scores expose specific regressions. | Fixture scores cannot estimate unseen model accuracy. |

## Choosing techniques

Start with the main failure you need to address. Follow a branch for each requirement. A multilingual extraction pipeline can use several techniques together.

```mermaid
flowchart TD
    Start{What needs improvement?}
    Start -->|Task interpretation| Prompt[Prompt engineering]
    Start -->|Machine-readable response| Schema[Structured output]
    Start -->|Facts in free text| Extract[Information extraction]
    Start -->|Different workload complexity| Route[Model routing]
    Start -->|Repeated or similar reports| Cache[Semantic caching]
    Start -->|Language variation| Language[Multilingual processing]
    Start -->|External data lookup| Tool[Function calling]
    Start -->|Many records| Batch[Batch processing]
    Start -->|Quality measurement| Eval[LLM evaluation]
    Cache --> Match{Exact cache key match?}
    Match -->|Yes| Reuse[Recheck evidence before reuse]
    Match -->|No| Fresh[Process separately and review similarity]
```

## CrisisFlow AI

The flagship project is a Streamlit research workspace for English, Malayalam and mixed-script disaster reports. It keeps reported facts, possible needs and reviewer decisions separate. It cannot dispatch aid or make emergency decisions.

### Implemented architecture

```mermaid
flowchart TD
    UI[Streamlit or CLI] --> Report[Single report or sequential batch row]
    Report --> Route[Normalize text and select model]
    Route --> Lookup{Eligible exact cache hit?}
    Lookup -->|Miss| Provider[Offline fixture or approved Groq request]
    Provider --> Schema[Pydantic validation]
    Schema --> Evidence[Check source evidence]
    Lookup -->|Hit| Evidence
    Evidence --> Result[New incident with pending review]
    Result --> Store[SQLite registry when enabled]
    Store --> Review[Human review]
    Route --> E5[Optional local E5 embeddings]
    E5 --> Store
```

1. Normalize the report and detect script hints. Automatic routing favors GPT-OSS 20B for routine cases and 120B for Malayalam, mixed script, longer reports or ambiguity cues.
2. Look up the normalized report with its task, provider, model, settings and prompt and schema versions. A cached extraction must pass evidence checks again. A rejected hit becomes a miss.
3. On a miss, offline mode supplies a hand-labelled fixture. Approved live requests use Groq and reserve an attempt in SQLite before sending. Invalid JSON or schema failures can stop processing.
4. Check quotations and numeric evidence. Clear unsupported values and flag uncertainty. Each result gets a new incident ID and pending review status.
5. When storage is enabled, keep review decisions separate from the extraction. Optional E5 vectors suggest duplicates. Reviewers decide whether to link records.

[Architecture details](01-crisisflow-ai/documentation/architecture.md) · [Pipeline](01-crisisflow-ai/shared/pipeline.py) · [Provider assessment](01-crisisflow-ai/documentation/model_assessment.md)

### Verified offline application

Six pages were verified offline. The four captures below show synthetic examples. [Incident Registry and AI Monitoring](01-crisisflow-ai/README.md#workspace) complete the workspace.

| Overview | Incident Analysis |
| --- | --- |
| [![Overview with historical attempt count](01-crisisflow-ai/screenshots/overview.png)](01-crisisflow-ai/screenshots/overview.png) | [![Flood report pending human review](01-crisisflow-ai/screenshots/extraction.png)](01-crisisflow-ai/screenshots/extraction.png) |
| **Batch Processing** | **LLM Evaluation** |
| [![Four successful rows and two exact cache hits](01-crisisflow-ai/screenshots/batch-results.png)](01-crisisflow-ai/screenshots/batch-results.png) | [![Fixture checks and embedding similarity](01-crisisflow-ai/screenshots/LLM-Evaluation.png)](01-crisisflow-ai/screenshots/LLM-Evaluation.png) |

## Evaluation results

The frozen milestone recorded **97 passing automated tests**. The following observations come from separate checks with different denominators.

| Evidence | Observed result | What it establishes |
| --- | --- | --- |
| Ten offline development fixtures | 10/10 valid JSON and schemas, 49/49 labelled fields, 8/8 expected missing values | The pipeline reproduced supplied labels. The fixture provider does not measure model accuracy. |
| Earlier English backend checks | GPT-OSS 20B returned minimal and full synthetic extractions. | Both requests succeeded. The full response misclassified “this morning” as urgency. |
| Held-out Malayalam flood report | GPT-OSS 120B matched 6/8 labelled fields and 7/7 quotations. | The location form and humanitarian category differed. Matching quotations cannot prove factual correctness. |
| Held-out English negation report | GPT-OSS 20B returned HTTP 400 `json_validate_failed`. | No extraction was returned. Negation and missing-count handling could not be scored. |
| Seven local E5 pairs | Different counts scored 0.9832 cosine similarity. English paraphrases scored 0.9698. | A higher score can hide a material difference. These examples do not calibrate a threshold. |

The held-out set contains 30 synthetic records across 29 distinct texts, with 14 English, 10 Malayalam and 6 mixed-script records. Only two were submitted. **The remaining 28 are unevaluated.** No live mixed-script or injection case was run. The two observations cannot establish general accuracy.

[Evaluation methodology and results](01-crisisflow-ai/documentation/evaluation.md) · [Synthetic data and HumAID restrictions](01-crisisflow-ai/documentation/dataset_assessment.md)

## Repository structure

```text
llm-engineering/
├── README.md
├── .gitignore
└── 01-crisisflow-ai/
    ├── 01-prompt-engineering/ … 09-llm-evaluation/   Guides and demos
    ├── application/                                 Streamlit pages and workspace
    ├── shared/                                      Pipeline, providers and storage
    ├── scripts/                                     CLI and verification utilities
    ├── tests/                                       Regression tests
    ├── datasets/samples/                            Three synthetic datasets
    ├── documentation/                               Architecture and assessments
    ├── screenshots/                                 Offline captures
    ├── .streamlit/config.toml
    ├── .env.example
    ├── requirements.txt
    └── README.md
```

## Getting started

From the collection root in Windows PowerShell, use Python 3.12. Run the setup once and keep subsequent commands in the project directory.

```powershell
Set-Location .\01-crisisflow-ai
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
$env:MAX_LIVE_REQUESTS = '0'
.venv\Scripts\python.exe -m scripts.analyze_incident --sample flood-ml
.venv\Scripts\python.exe 09-llm-evaluation\demo.py
.venv\Scripts\python.exe -m streamlit run application/app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

Open [the local workspace](http://127.0.0.1:8502) and select an offline fixture. Disable similarity checks unless you have separately prepared the [local E5 model](01-crisisflow-ai/README.md#offline-use). Model weights are excluded from the repository.

### Provider configuration

Offline fixtures require no API key. Groq is the live provider. The [configuration template](01-crisisflow-ai/.env.example) defines the primary, fallback and comparison model IDs. The historical account listing included both GPT-OSS models and Qwen. Qwen extraction remains untested.

- Keep `MAX_LIVE_REQUESTS=0` and `GROQ_API_KEY` blank for offline learning. Process environment variables override the project’s `.env` file.
- If an authorized provider setup is needed later, copy the template to a new project-local `.env` only if one does not already exist. Enter the key privately there or use a secret manager to supply the process variable. Keep keys out of commands, screenshots and Git.
- The private ledger is excluded. Six of eight attempts have been consumed. Any further provider access requires separate approval. Use synthetic reports only. HumAID redistribution and third-party processing remain uncleared.

## Known limitations and future learning progression

Live UI extraction remains pending. Offline analysis accepts only ten exact fixtures. Function calling is mock-only, non-exact semantic reuse is disabled and multilingual verification is partial. Human review remains necessary even for schema-valid results.

For further study, start with the [prompt guide](01-crisisflow-ai/01-prompt-engineering/README.md) and trace an untrusted report through the [schema](01-crisisflow-ai/shared/schemas.py) and [evidence checks](01-crisisflow-ai/shared/evidence.py). Then compare the labelled [embedding pairs](01-crisisflow-ai/datasets/samples/embedding_pairs.json) and explain why a changed count matters. Finally, use the [evaluation guide](01-crisisflow-ai/09-llm-evaluation/README.md) to design separate checks for negation, missing values and language coverage before considering any new live evaluation.
