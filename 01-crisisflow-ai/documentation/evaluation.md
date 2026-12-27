# Phase 3 evaluation

The fixed [held-out set](../datasets/samples/evaluation_incidents.jsonl) contains 30 synthetic records and 29 distinct texts. It has 14 English, 10 Malayalam and 6 mixed-script reports. The ten development fixtures have no text overlap with this set. The held-out cases include four negation examples, three injection attempts, two conflicting counts, two ambiguous reports, two multiple-hazard cases, a repeat and location and count variants. Labels are human-authored expectations for selected fields. Some reports admit multiple plausible categories.

## Method

Run `.venv\Scripts\python.exe 09-llm-evaluation\demo.py` for fixture regression. The evaluator checks ID alignment and refuses mixed provider sources. It computes exact equality for each annotated field, including list order and null values. Missing-value correctness counts only explicitly labelled nulls. Tagged cases require all labelled fields to match and review to remain pending. Failed rows count as misses for end-to-end classification. JSON and schema rates use only attempts with a parseable response or a parsing or schema failure. Transport and server rejections have no returned JSON to assess. Evidence outcomes count validated records without warnings.

Classification accuracy is the fraction of matching labels. Macro precision, recall and F1 average equally across the union of observed truth and prediction classes with zero for undefined class scores. The evaluator reports language-specific sample counts, token coverage, latency and cache outcomes. A metric with no eligible observations is unavailable. Embedding similarity is separate from extraction evaluation.

## Offline regression

The ten development fixtures supply their own expected values. The demonstration checks serialization, pipeline behavior and validation. It cannot estimate model accuracy.

| Measure | Result |
|---|---|
| JSON and schema validity | 10/10 each |
| Disaster classification | 10/10, macro precision, recall and F1 each 1.0 across 6 classes |
| Humanitarian classification | 10/10, macro precision, recall and F1 each 1.0 across 5 classes |
| All labelled fields | 49/49 |
| Affected count and missing values | 10/10 and 8/8 |
| Negation and injection fixtures | 1/1 each |
| No evidence warnings | 10/10 |
| Both classifications by script | English 8/8, Malayalam 1/1, mixed 1/1 |
| Cache and tokens | 10 disabled, 0 live calls, token usage unavailable |
| Latency | 16 ms total across 10 records in one run |

The batch demo processed five rows, four successes and one invalid blank. It recorded one exact hit, one potential duplicate, three fixture calls and zero live requests. The measured total was 36,734 ms including first-time local E5 initialization. No held-out predictions were generated offline.

## Live observations

Only two of 30 held-out records were submitted. Both used strict schema, manual model selection, low reasoning effort, 3,072 completion tokens and no retries, repair, fallback or cache. The prompt version was 1.1.0 and schema version 1.0.0.

| Case | Model | Status | Input / output / total tokens | Latency |
|---|---|---|---|---|
| ml-live | GPT-OSS 120B | Validated, review pending | 928 / 696 / 1,624 | 1,625 ms |
| en-live | GPT-OSS 20B | HTTP 400 json_validate_failed | Unavailable | 703 ms |

The Malayalam result contained flood, eight affected people, a damaged bridge, blocked road, unavailable electricity and null date. All seven quotations matched the source. Six of eight labelled fields matched exactly. The predicted location പുഴക്കര is the base form of the labelled പുഴക്കരയിൽ. The model selected affected_individuals instead of infrastructure_and_utility_damage. Both count as strict mismatches. The affected count and the labelled null date matched. The English request returned no extraction, so negation behavior and missing count correctness are unavailable for that case.

One of two requests returned an extraction. Among returned results, JSON, schema and evidence checks passed 1/1 each. Disaster classification matched 1/1 and humanitarian classification matched 0/1. The English server rejection was an end-to-end failure. No live mixed-language or injection case was run. These observations are insufficient to infer general model performance. The remaining 28 cases are unevaluated. The cumulative ledger is six of eight. Live function calling remains pending.
