# Provider assessment

Groq lists openai/gpt-oss-20b and openai/gpt-oss-120b in production and qwen/qwen3.8-27b in preview. All have 131,072 context tokens. Output limits are 65,536 for both OSS models and 16,384 for Qwen. Use 20B provisionally for routine cases, 120B for complex cases and Qwen for comparison. [Catalog](https://console.groq.com/docs/models)

All three list strict JSON Schema, JSON mode and local tool calling. Require every property, allow nullable unknowns and forbid extra properties. Use separate tool requests. Only Qwen lists parallel tool calls among these candidates. [Schemas](https://console.groq.com/docs/structured-outputs) · [Tools](https://console.groq.com/docs/tool-use)

Published free-plan limits per model are 10 requests/minute, 100/day, 8,000 tokens/minute and 200,000/day. Account eligibility and balances require confirmation. No key was configured. Verify accessible IDs using the official list endpoint before live evaluation. Test English and Malayalam independently for evidence fidelity, omissions and negation. [Limits](https://console.groq.com/docs/rate-limits)

Phase 1 uses mocked SDK transport and synthetic fixtures. Account access and free-tier eligibility remain unverified. Require credentials, account confirmation and explicit approval for a maximum of four attempts across Phase 1. Count retries and stop on rate limiting. Local caps cannot reserve shared Recall Intelligence AI quota.

## Phase 2 account check

One official listing returned openai/gpt-oss-20b, openai/gpt-oss-120b and qwen/qwen3.8-27b. The account owner confirmed free-plan eligibility and approved eight cumulative attempts. One English request failed with invalid_request. The diagnostic request was declined. The precise failure cause and live extraction performance remain unresolved. Tool calling was exercised only with a mocked transport.

## Phase 2.1 structured output verification

Two earlier full requests returned HTTP 400. The diagnostic identified json_validate_failed. The Phase 2.1 minimal request succeeded on GPT-OSS 20B with flood and 12 affected people, using 280 input and 104 completion tokens. The complete request succeeded with 860 input and 257 completion tokens. The cumulative ledger reached four of eight attempts.

The full request expands local schema references, retains all required fields and closed objects, and uses low reasoning effort, include_reasoning=false and a 3,072-token ceiling for GPT-OSS. These changes were tested together. The individual cause of the earlier failure remains undetermined. Strict JSON Schema, Pydantic validation and source evidence checks remain active. The successful synthetic result still needs review because it classified “this morning” as an urgency indicator. [Structured output](https://console.groq.com/docs/structured-outputs) · [Reasoning](https://console.groq.com/docs/reasoning)

## Phase 3 live verification

GPT-OSS 120B returned a valid Malayalam extraction on the synthetic flood case. Its location form and humanitarian category differed from the expected labels. GPT-OSS 20B returned HTTP 400 json_validate_failed on the English negation case. No retry was made. See [evaluation results](evaluation.md). Both models document local tools without parallel calls. The statistics tool remains mock-tested only. [Groq tool support](https://console.groq.com/docs/tool-use/overview)

## Local embeddings

The Apache 2.0 paraphrase-multilingual-MiniLM-L12-v2 card reports 384 dimensions and 50 languages. English is listed and Malayalam is absent. Verify bilingual retrieval and hard negatives before enabling any similarity decision. [Languages](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/raw/main/README.md)

Phase 2 selected intfloat/multilingual-e5-small, published by intfloat under MIT. The card describes 100 XLM-R languages. Malayalam appears in the XLM-R list and is indirectly documented for E5. No language-specific accuracy guarantee follows. [E5 card](https://huggingface.co/intfloat/multilingual-e5-small) · [XLM-R language list](https://github.com/facebookresearch/fairseq/blob/main/examples/xlmr/README.md)

The local snapshot at revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 includes 470,641,600 bytes of safetensors weights and four tokenizer/configuration files. CPU PyTorch 2.8.0+cpu and Transformers 4.57.3 produced normalized 384-dimensional vectors. Each input uses the query prefix, attention-mask mean pooling and L2 normalization. Inputs exceeding 512 tokens including special tokens are rejected. Remote code is disabled. [Files](https://huggingface.co/intfloat/multilingual-e5-small/tree/main)

Seven synthetic pairs yielded cosine scores of 0.969841 for English paraphrases, 0.967207 for Malayalam paraphrases, 0.870659 for English–Malayalam equivalents, 0.926949 for different locations, 0.983170 for different counts, 0.967110 for reversed damage polarity and 0.813301 for unrelated reports. These examples illustrate why semantic reuse remains disabled. They do not establish accuracy or calibrated thresholds.
