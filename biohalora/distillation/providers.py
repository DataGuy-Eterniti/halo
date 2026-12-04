"""OpenAI-compatible teacher provider clients (Baseten, Nebius). Env-only credentials, no logging."""

import json
import os
import urllib.request

PROVIDERS = {
    "baseten": {"env_key": "BASETEN_API_KEY", "env_base": "BASETEN_BASE_URL",
                "default_base": "https://bridge.baseten.co/v1"},
    "nebius": {"env_key": "NEBIUS_API_KEY", "env_base": "NEBIUS_BASE_URL",
               "default_base": "https://api.studio.nebius.ai/v1"},
}


def provider_config(provider):
    """Resolve a provider's credentials and base URL from the environment, without exposing the key."""
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
    spec = PROVIDERS[provider]
    key = os.environ.get(spec["env_key"])
    if not key:
        raise RuntimeError(f"{spec['env_key']} is required and must come from the environment")
    base = os.environ.get(spec["env_base"], spec["default_base"]).rstrip("/")
    return {"provider": provider, "api_key": key, "base_url": base}


def chat(config, model, messages, temperature=0.2, max_tokens=1024, timeout=60.0):
    """POST a chat completion to an OpenAI-compatible endpoint; return the assistant content string."""
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens, "stream": False}
    request = urllib.request.Request(
        config["base_url"] + "/chat/completions", data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + config["api_key"]})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - provider-controlled https
        data = json.loads(response.read().decode())
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Provider returned no choices")
    return choices[0]["message"]["content"]
