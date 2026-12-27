# LLM evaluation

Run `.venv\Scripts\python.exe 09-llm-evaluation\demo.py` from the project root. The command scores the ten development fixtures through the shared pipeline and inventories the separate held-out set. Fixture measurements test pipeline consistency. No live requests or held-out predictions are generated.

See [evaluation methodology](../documentation/evaluation.md) for metric definitions, denominators and separately reported live observations.
