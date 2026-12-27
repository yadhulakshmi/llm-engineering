# Development plan

- Phase 0 establishes local dependencies, smoke checks, source assessment and architecture. Dataset clearance and account checks remain open.
- Phase 1 implements shared prompts, nullable schemas, evidence checks and a Groq adapter with offline fixtures. Live verification remains subject to credentials, free-plan confirmation and explicit approval. Use the configured primary model only.
- Phase 2 implements multilingual E5-small with CPU PyTorch and Transformers, exact caching, semantic candidate retrieval, duplicate suggestions and a read-only tool. The live structured request failed and tool verification used a mocked transport. Resolve the provider error before live evaluation.
- Phase 2.1 verified strict English extraction on GPT-OSS 20B. The earlier rejection cause remains uncertain. Malayalam, GPT-OSS 120B and live tools remain unverified.
- Phase 3 implements bounded sequential batches, fixture regression and a synthetic held-out set. One Malayalam extraction succeeded and one English negation request failed. Live tool verification and broader evaluation remain pending. Require separate approvals for any further live calls.
- Phase 4 adds Streamlit on port 8502, built-in Altair charts, local review actions and application tests. Live application verification remains pending. Review the publication checklist before any commit.

Create demonstrations only when implemented. Commit after review and publish only after explicit approval.
