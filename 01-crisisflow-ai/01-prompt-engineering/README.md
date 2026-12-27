# prompt engineering

Inspect the versioned system instructions and separate JSON user message. Report text stays inside the untrusted_report string.

Run from the repository root in PowerShell.

```powershell
.venv\Scripts\python.exe 01-prompt-engineering\demo.py
```

Use `--sample flood-ml` or `--sample flood-en` to select synthetic input. Offline output uses hand-labelled fixtures where extraction is shown. After account verification and explicit approval, follow the root README and append `--live --approved-free-plan` to request Groq inference.
