"""List the models your API key can use (model names change often).

    python scripts/list_models.py
Then set LLM_MODEL (chat with tool calling) and VLM_MODEL (vision) in .env if the defaults are gone.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dockwatch.llm import get_llm  # noqa: E402

llm = get_llm()
if llm is None:
    sys.exit("No GROQ_API_KEY / GEMINI_API_KEY found (set one in .env).")
print(f"Provider: {llm.provider}. Current defaults: LLM_MODEL={llm.chat_model}  VLM_MODEL={llm.vision_model}\n")
for m in sorted(llm.client.models.list(), key=lambda m: m.id):
    print(" ", m.id)
print("\nQuick check of the chat model:")
print(" ", llm.complete("Reply with the single word: ready", cache=False, max_tokens=10))
