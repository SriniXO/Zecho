"""List the models your LLM provider offers, to pick LLM_MODEL in the repo-root .env.

Run from backend/:  python -m scripts.llm_models [filter]
e.g. `python -m scripts.llm_models gpt-oss` shows only model IDs containing "gpt-oss".
Uses the same .env settings as the app (see app/llm/providers.py). Sends one request, costs no tokens.
"""

from __future__ import annotations

import sys

import openai

from app import config  # noqa: F401  (loads the repo-root .env)
from app.llm.providers import LLMConfigError, model_name, resolve


def main() -> int:
    try:
        s = resolve()
    except LLMConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"provider: {s.provider}  ({s.base_url})")
    print(f"model the app will use by default: {model_name()}")
    try:
        ids = sorted(m.id for m in openai.OpenAI(api_key=s.api_key, base_url=s.base_url).models.list())
    except openai.APIError as exc:
        print(f"could not list models: {exc}", file=sys.stderr)
        return 1
    wanted = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    shown = [i for i in ids if wanted in i.lower()]
    print(f"{len(shown)} of {len(ids)} models" + (f" matching {wanted!r}" if wanted else "") + ":")
    for i in shown:
        print(f"  {i}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
