#!/usr/bin/env python3
"""Week 3 smoke test: one tiny Gemini call to AGENT_MODEL, with the agent's thinking settings.

Run (from this folder):
  .venv/bin/python check_gemini.py

Reads GOOGLE_API_KEY and AGENT_MODEL from .env and never prints the key. Exactly one model call:
google-genai doesn't retry unless asked to. If the model isn't found, it lists the model names
this key can see that contain "flash-lite" (a listing, not a model call) and exits with 1.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MODEL = os.getenv("AGENT_MODEL") or DEFAULT_MODEL

# The agent's thinking settings. Google's notes for this model say multi-step tool-calling agents
# need "medium" so it doesn't stop calling tools early; include_thoughts asks for a thought
# summary, so this same call shows whether the model returns one.
THINKING = types.ThinkingConfig(thinking_level="medium", include_thoughts=True)
TIMEOUT_MS = 60_000  # google-genai counts request timeouts in milliseconds


def list_flash_lite(client: genai.Client) -> None:
    """Names only: the models this key can see with "flash-lite" in the name."""

    try:
        names = sorted(m.name for m in client.models.list() if m.name and "flash-lite" in m.name)
    except errors.APIError as exc:
        print(f"Could not list models: HTTP {exc.code} {exc.status}")
        return
    print('Models this key can see with "flash-lite" in the name:')
    for name in names or ["(none)"]:
        print(f"  {name}")


def main() -> int:
    """Make the one call, then report what came back: never the key."""

    if not os.getenv("GOOGLE_API_KEY"):
        print("GOOGLE_API_KEY is missing from .env")
        return 1

    # Reads GOOGLE_API_KEY from the environment; never hardcode keys.
    client = genai.Client(http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents="Reply with the single word: ok",
            config=types.GenerateContentConfig(thinking_config=THINKING),
        )
    except errors.APIError as exc:
        if exc.code == 404:
            print(f"Model not found: {MODEL}")
            list_flash_lite(client)
            return 1
        # The API's own message (a bad key, or a 429 with its retry delay); it never holds the key.
        print(f"Gemini API error: HTTP {exc.code} {exc.status}: {exc.message}")
        return 1
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"Call failed: {type(exc).__name__}")  # the kind only: details can hold a URL
        return 1

    content = response.candidates[0].content if response.candidates else None
    parts = (content.parts if content else None) or []
    source = "AGENT_MODEL" if os.getenv("AGENT_MODEL") else "default, AGENT_MODEL not set"
    print("key works")
    print(f"model: {MODEL} ({source}; served as {response.model_version})")
    print(f"reply: {response.text!r}")  # .text skips thought parts
    print(f"thought summary returned: {'yes' if any(part.thought for part in parts) else 'no'}")
    usage = response.usage_metadata
    if usage:
        print(
            f"tokens: prompt {usage.prompt_token_count}, thinking {usage.thoughts_token_count}, "
            f"reply {usage.candidates_token_count}, total {usage.total_token_count}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
