"""One small client for Groq or Gemini, through their OpenAI-compatible APIs.

Set ONE of these (environment variable, .env, or Streamlit secrets):
    GROQ_API_KEY=...      or      GEMINI_API_KEY=...
Optional overrides:
    LLM_PROVIDER=groq|gemini   LLM_MODEL=...   VLM_MODEL=...

Model names change often. Run `python scripts/list_models.py` to see what your
key can use, then set LLM_MODEL / VLM_MODEL if the defaults are gone.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .config import DATA_DIR

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key": "GROQ_API_KEY",
             "chat": "openai/gpt-oss-120b", "vision": "qwen/qwen3.6-27b"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key": "GEMINI_API_KEY",
               "chat": "gemini-2.5-flash", "vision": "gemini-2.5-flash"},
}
CACHE_DIR = DATA_DIR / "cache" / "llm"


def secret(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    try:  # Streamlit Cloud / HF Spaces secrets
        import streamlit as st
        return st.secrets.get(name)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return None


def _load_dotenv() -> None:
    env = Path(__file__).resolve().parent.parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


class LLM:
    def __init__(self, provider: str, api_key: str):
        from openai import OpenAI
        p = PROVIDERS[provider]
        self.provider = provider
        self.client = OpenAI(base_url=p["base_url"], api_key=api_key)
        self.chat_model = secret("LLM_MODEL") or p["chat"]
        self.vision_model = secret("VLM_MODEL") or p["vision"]

    def reasoning_args(self) -> dict:
        """Ask reasoning models to think briefly (faster, and the answer is not crowded out)."""
        return {"reasoning_effort": "low"} if "gpt-oss" in self.chat_model else {}

    def complete(self, prompt: str, system: str | None = None, temperature: float = 0.2,
                 cache: bool = True, max_tokens: int = 400) -> str:
        """A single prompt -> text, cached on disk so reruns cost nothing."""
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        key = hashlib.sha256(json.dumps([self.chat_model, msgs, temperature]).encode()).hexdigest()[:24]
        path = CACHE_DIR / f"{key}.json"
        if cache and path.exists():
            return json.loads(path.read_text())["text"]
        # Reasoning models (gpt-oss, Qwen3) spend tokens thinking before they answer, so a small
        # max_tokens can return an empty reply. Give them room and ask for light reasoning.
        resp = self.client.chat.completions.create(model=self.chat_model, messages=msgs,
                                                   temperature=temperature, max_tokens=max(max_tokens, 1500),
                                                   **self.reasoning_args())
        text = (resp.choices[0].message.content or "").strip()
        if cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": text}))
        return text


def get_llm() -> LLM | None:
    """The configured LLM, or None when no key is set (the app then runs offline)."""
    _load_dotenv()
    wanted = secret("LLM_PROVIDER")
    order = [wanted] if wanted in PROVIDERS else list(PROVIDERS)
    for name in order:
        key = secret(PROVIDERS[name]["key"])
        if key:
            return LLM(name, key)
    return None
