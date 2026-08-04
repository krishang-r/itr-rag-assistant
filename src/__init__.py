"""ITR RAG assistant.

Loads .env here, once, so every entry point sees the same environment regardless
of where it was started from.

`load_dotenv()` with no arguments searches upward from the *current working
directory*. That makes the working directory part of the configuration: with the
file at src/.env, `python -m src.evaluate` from the repo root finds nothing and
reports "no API keys", while the identical code run from src/ works. Looking in
both known locations explicitly removes the trap.

Repo root wins if a variable is defined in both (load_dotenv does not override
values that are already set).
"""

from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

for _env_path in (ROOT / ".env", ROOT / "src" / ".env"):
    if _env_path.exists():
        load_dotenv(_env_path)
