# HumAID

Phase 3 reviewed the QCRI card and license again. CC BY-NC-SA 4.0 permits noncommercial copying and adaptation under its conditions. It supports local noncommercial research and a genuinely noncommercial portfolio in principle. A portfolio promoting commercial services needs separate assessment. The license does not settle privacy rights, platform restrictions or permission to transfer individual posts to a provider. Publisher pages were inaccessible and the archive page did not expose usable terms. Permission for third-party processing remains unresolved. Aggregate metrics may differ from adapted content, but publication clearance for this dataset is still pending. Do not publish raw posts or assume that derived outputs are unrestricted. [QCRI card](https://huggingface.co/datasets/QCRI/HumAID-all) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [Publisher terms](https://crisisnlp.qcri.org/terms-of-use.html)

No HumAID records were downloaded or transmitted. Phase 3 uses 30 original synthetic held-out records with 29 distinct texts, separate from the ten development fixtures. See [evaluation](evaluation.md).

Phase 2 used only synthetic reports and seven labelled local embedding pairs. HumAID clearance and inspection remain pending.

Phase 1 uses ten explicitly labelled synthetic English, Malayalam and mixed-script reports. HumAID clearance and sample inspection remain pending. No HumAID records will be downloaded or transmitted during this phase.

Qatar Computing Research Institute publishes the English Twitter corpus. The viewer shows about 53,500 training rows, ten class_label values and tweet_text. The file listing offers train, validation and test Parquet files totaling 7.22 MB. Download execution remains unverified. [Viewer](https://huggingface.co/datasets/QCRI/HumAID-all) · [Files](https://huggingface.co/datasets/QCRI/HumAID-all/tree/main/data)

The card declares CC BY-NC-SA 4.0. Credit creators and source, link the license, indicate changes, restrict use to noncommercial purposes and apply the same license to shared adaptations. Confirm additional platform and publisher restrictions before redistribution. [License](https://creativecommons.org/licenses/by-nc-sa/4.0/)

The publisher pages were inaccessible during review. The archive terms and third-party processing permission remain unresolved. Hold raw downloads and external processing pending clarification. [Dataset](https://crisisnlp.qcri.org/humaid_dataset.html) · [Terms](https://crisisnlp.qcri.org/terms-of-use.html) · [Archive](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/A7NVF7)

Inspection covered metadata only. Missing counts and label frequencies remain unknown. After clearance, inspect a local sample for nulls, blanks, duplicates and class counts by split. Keep handles, names, phone numbers, precise locations and injury details out of logs and Git. Export aggregates only.

Use class_label for humanitarian_category evaluation. Disaster_type and incident facts require independent annotations. Freeze the source revision, sort eligible test rows by stable ID, remove training overlaps and sample five per class without replacement using NumPy seed 2027. Record shortfalls and private IDs. Report macro F1 and class recall with small-sample caveats.

Maintain separate explicitly synthetic labelled sets for English extraction, Malayalam extraction, bilingual duplicate pairs, missing fields, negation and conflicts, injection and malformed responses. Annotate evidence spans and expected abstentions. Keep synthetic reports out of real incident views.
