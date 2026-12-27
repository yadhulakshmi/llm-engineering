# Incident review architecture

## Phase 1 implementation

The single-report pipeline limits input to 4,000 characters, applies NFC and uses ASCII letters and Malayalam script as lightweight language hints. Other Latin-script languages may appear English. The system prompt and JSON user message isolate report commands. The provider receives the extraction schema only. Application code generates UUIDs, monotonic latency, usage metadata and pending review status.

Prompt and schema versions are both 1.0.0. Pydantic rejects extra fields, negative counts and invalid types. JSON or schema failure stops processing. For populated factual fields the validator checks normalized quotations against the report, checks list items and dates verbatim and requires an exact digit sequence for a count. Spelled-out counts without matching digits require review. Unsupported fields are cleared to null, unknown or an empty list and flagged in warnings and uncertainties.

Substring matches cannot establish meaning, negation, attribution or whether a number refers to people. Reviewers must check classifications, status values, the summary and possible inferred needs against the source. The offline fixtures use full-report quotes. A successful validation still requires review.

## Phase 2 implementation

Automatic routing selects the primary model for routine reports. Malayalam, mixed script, more than 800 characters, multiple hazard terms or ambiguity cues select the secondary model. These are workload heuristics. Manual selection fixes one configured model. Automatic recovery permits one regeneration from the original report and one alternate model attempt for eligible errors. Authentication, invalid requests, rate limits and exhausted budgets stop processing.

The ignored phase1.sqlite3 ledger reserves an attempt in a BEGIN IMMEDIATE transaction before each SDK call. The cumulative ceiling is eight. SDK retries are disabled. An optional application retry consumes a separate slot. The statistics tool validates a fixed grouping argument and reads aggregate counts using a read-only SQLite connection. The tool request and follow-up each consume a slot.

The optional incidents.sqlite3 store saves normalized text, extraction, metadata, vector identity, creation time and duplicate links. The exact cache key includes the report, extraction task, versions, provider, routed model and settings. Only successful original extractions qualify. Cache hits recheck evidence and generate a new UUID and pending review state. Comparisons can bypass cache reads and writes.

Semantic retrieval uses compatible E5 vectors. Default thresholds are 0.92 for retrieval and 0.90 for duplicate suggestions. These are uncalibrated. Similarity cannot prove material equivalence. Every distinct report requires fresh inference. Different quantities, negation and conflicting extracted material fields suppress duplicate suggestions. Reviewers must decide whether to link reports. No automatic merging occurs.

## Phase 3 implementation

Batch processing checks the configured record limit before inference, reads UTF-8 CSV or JSONL and routes valid reports sequentially through the existing pipeline. Invalid rows fail independently. Authentication, rate limits or exhausted budgets halt further provider requests. JSONL exports preserve review status, attempts, routing, cache provenance and duplicate suggestions. The demo uses a temporary store and local CPU embeddings.

Prompt 1.1.0 separates reported time from urgency and instructs the model to exclude negated events and conflicting counts. Evidence validation removes recognized standalone temporal phrases from urgency while preserving time and flagging the correction for review. This limited rule does not resolve arbitrary semantic ambiguity. Evaluation separates synthetic fixture regression, live extractions and embedding comparisons.

## Phase 4 workspace

The Streamlit entry point dispatches six pages. Session state retains submitted results across reruns. A shared, locked E5 resource initializes lazily. The registry uses parameterized SQLite queries to store review notes and statuses separately from the original extraction. Failure records contain sanitized categories, model and latency only. The live form requires an approved one-case ceiling and a confirmation before submitting. A read-only ledger check precedes atomic reservation.

## Planned architecture

```mermaid
flowchart TD
 Input --> Validate --> Cache
 Cache -->|miss| Route --> Prompt --> Provider --> Check
 Check -->|bounded repair or fallback| Route
 Cache -->|verified match| Check
 Check --> Duplicates --> SQLite --> Review
 Provider --> Metrics
 Cache --> Metrics
 Check --> Metrics
```

Shared ingestion accepts single reports, CSV batches and suitable TXT or JSON inputs. Validate shape, size and privacy before inference. Preserve original evidence offsets through Unicode normalization and English or Malayalam language identification. Treat reports as untrusted data.

The router selects a configured model and records its reason. Versioned prompts feed a provider interface for structured generation, usage and errors. Groq is the first adapter. Validate Pydantic output and check evidence against source text. Bound repairs, retries and fallback by timeout and remaining calls. Route unresolved cases to review. Allow only validated, allowlisted read-only functions.

Store reported facts, inferred possible needs, uncertainty, missing values and human verification separately. Keep unknown dates, places, casualties, affected counts and quantities null. Attach evidence spans and flag conflicts. Valid structure alone cannot prove accuracy. Treat confidence as an uncalibrated signal.

Check exact matches first. Require matching task, prompt, schema and model settings. Semantic candidates require conservative equivalence across all material facts including locations, dates, quantities and negation. Infer afresh on doubt. Revalidate evidence and assign fresh identity and review state. Bypass caches for comparisons.

Embeddings suggest duplicate pairs only. Persist separate SQLite records and reviewer decisions. Reviewers inspect evidence, edit or reject fields and link duplicates manually.

Record requested and actual models, routing reason, prompt and schema versions, input/output/total tokens, latency, cache outcome, retries, fallback, status and error category. Streamlit will expose Overview, Incident Analysis, Batch Processing, Model Comparison, Incident Intelligence and Engineering and Evaluation.
