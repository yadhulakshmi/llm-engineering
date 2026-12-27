# Batch processing

Run `.venv\Scripts\python.exe 08-batch-processing\demo.py` from the project root. The offline demo uses three distinct synthetic fixtures, one repeat and one invalid row. It uses a temporary SQLite database and local E5 embeddings. Use `--no-embeddings` to skip duplicate suggestions.

Use `--input path.csv` or `--input path.jsonl` with a report field and optional id. Use `--output results.jsonl` to create a new UTF-8 file. The default limit is five rows. Unsupported inputs fail individually. No API calls are made.
