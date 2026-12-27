# structured output

Inspect the strict extraction schema and a validated English fixture. Every property is required and unknown scalars accept null.

Run from the repository root in PowerShell.

```powershell
.venv\Scripts\python.exe 02-structured-output\demo.py
```

Use `--sample flood-ml` or `--sample flood-en` to select synthetic input. Offline output uses hand-labelled fixtures where extraction is shown. After account verification and explicit approval, follow the root README and append `--live --approved-free-plan` to request Groq inference.
