import unicodedata


def normalize(report: str) -> str:
    if not isinstance(report, str) or not report.strip():
        raise ValueError("Report must contain text")
    if len(report) > 4000:
        raise ValueError("Maximum report length is 4000 characters")
    return unicodedata.normalize("NFC", report.strip())


def detect_language(report: str) -> str:
    latin = any(char.isascii() and char.isalpha() for char in report)
    malayalam = any("\u0d00" <= char <= "\u0d7f" for char in report)
    if latin and malayalam:
        return "mixed"
    if malayalam:
        return "malayalam"
    return "english" if latin else "unknown"
