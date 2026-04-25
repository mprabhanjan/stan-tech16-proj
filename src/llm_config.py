"""
LLM factory for CrewAI 1.x.

CrewAI 1.9+ ships native providers for OpenAI and Anthropic; other providers
(Groq, Ollama, …) fall back to LiteLLM.

Provider       | Extra package needed
---------------|-----------------------------------------------------
openai         | none (bundled with crewai)
anthropic      | pip install anthropic
groq           | pip install litellm
ollama         | pip install litellm
(anything else)| pip install litellm

Change provider by setting LLM_PROVIDER (and the matching API key) in .env.
"""
from __future__ import annotations

import os
from crewai import LLM

# Map provider name → (default model, env-var for API key, extra pkg hint)
_PROVIDERS: dict[str, tuple[str, str, str]] = {
    "openai":    ("gpt-4o",                        "OPENAI_API_KEY",    ""),
    "anthropic": ("claude-3-5-sonnet-20241022",    "ANTHROPIC_API_KEY", "pip install anthropic"),
    "groq":      ("llama3-70b-8192",               "GROQ_API_KEY",      "pip install litellm"),
    "ollama":    ("llama3",                        "",                  "pip install litellm"),
}


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> LLM:
    """
    Return a configured CrewAI LLM.

    All arguments fall back to .env values:
        LLM_PROVIDER    (default: openai)
        LLM_MODEL       (default: per-provider default above)
        LLM_TEMPERATURE (default: 0.1)
    """
    provider    = provider    or os.getenv("LLM_PROVIDER", "openai")
    temperature = temperature if temperature is not None \
                  else float(os.getenv("LLM_TEMPERATURE", "0.1"))

    if provider not in _PROVIDERS:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            f"Supported: {list(_PROVIDERS)}. "
            f"Set LLM_PROVIDER in .env."
        )

    default_model, api_key_env, extra_hint = _PROVIDERS[provider]
    resolved_model = model or os.getenv("LLM_MODEL", default_model)
    api_key        = os.getenv(api_key_env) if api_key_env else None

    # crewai LLM accepts "provider/model" or plain "model"
    full_model = f"{provider}/{resolved_model}"

    kwargs: dict = {"model": full_model, "temperature": temperature}
    if api_key:
        kwargs["api_key"] = api_key

    try:
        return LLM(**kwargs)
    except ImportError as exc:
        hint = f"  Run: {extra_hint}" if extra_hint else ""
        raise ImportError(
            f"Provider '{provider}' requires an extra package.\n{hint}\n"
            f"Original error: {exc}"
        ) from exc
