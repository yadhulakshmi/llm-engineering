from pathlib import Path

from dotenv import dotenv_values


def test_safe_defaults():
    config = dotenv_values(Path(__file__).resolve().parents[1] / ".env.example", interpolate=False)
    assert config["GROQ_API_KEY"] == ""
    assert config["MAX_LIVE_REQUESTS"] == config["MAX_RETRIES"] == "0"
    assert 1 <= int(config["MAX_CONCURRENCY"]) <= 2
    assert config["STREAMLIT_PORT"] == "8502"
    assert config["GROQ_PRIMARY_MODEL"] != config["GROQ_FALLBACK_MODEL"]
