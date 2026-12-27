"""Offline checks. Never load credentials or print environment values."""
import asyncio
import socket
import sqlite3
import sys
from importlib.metadata import version
from pathlib import Path

import dotenv
import groq
import httpx
import numpy
import pandas
import pydantic
import pytest
import sklearn


def main():
    root = Path(__file__).resolve().parents[1]
    if Path(sys.prefix).resolve() != root / ".venv" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use the project Python 3.12 environment")
    print(sys.version.split()[0], "SQLite", sqlite3.sqlite_version, "pip", version("pip"))
    for line in (root / "requirements.txt").read_text().splitlines():
        if not line.strip() or line.startswith(("#", "--")):
            continue
        name, expected = line.split("==")
        actual = version(name)
        print(name, actual)
        if actual != expected:
            raise SystemExit("Version mismatch")
    asyncio.run(asyncio.sleep(0))
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind(("127.0.0.1", 8502))
        except OSError:
            raise SystemExit("Port 8502 unavailable")
    print("Local port 8502 available")


if __name__ == "__main__":
    main()
