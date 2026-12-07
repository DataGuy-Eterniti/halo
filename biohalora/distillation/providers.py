"""OpenAI-compatible teacher provider clients. Credentials come only from the environment."""

import json
import os
import urllib.request

PROVIDERS = {
    "baseten": {"env_key": "BASETEN_API_KEY", "env_base": "BASETEN_BASE_URL",
                "default_base": "https://bridge.baseten.co/v1"},
    "nebius": {"env_key": "NEBIUS_API_KEY", "env_base": "NEBIUS_BASE_URL",
               "default_base": "https://api.studio.nebius.ai/v1"},
    "mistral": {"env_key": "MISTRAL_API_KEY", "env_base": "MISTRAL_BASE_URL",
                "default_base": "https://api.mistral.ai/v1"},
    "openrouter": {"env_key": "OPENROUTER_API_KEY", "env_base": "OPENROUTER_BASE_URL",
                   "default_base": "https://openrouter.ai/api/v1"},
    "nvidia": {"env_key": "NVIDIA_API_KEY", "env_base": "NVIDIA_BASE_URL",
               "default_base": "https://integrate.api.nvidia.com/v1"},
}


def provider_config(provider):
    """Resolve a provider's credentials and base URL without exposing the key."""
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
    spec = PROVIDERS[provider]
    key = os.environ.get(spec["env_key"])
    if not key:
        raise RuntimeError(f"{spec['env_key']} is required and must come from the environment")
    base = os.environ.get(spec["env_base"], spec["default_base"]).rstrip("/")
    return {"provider": provider, "api_key": key, "base_url": base}


def available_providers():
    """Report configured providers without returning any credential."""
    return {name: bool(os.environ.get(spec["env_key"])) for name, spec in PROVIDERS.items()}


def chat_with_usage(config, model, messages, temperature=0.2, max_tokens=1024, timeout=60.0):
    """POST a chat completion and return content, usage and the provider's model id."""
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens, "stream": False}
    request = urllib.request.Request(
        config["base_url"] + "/chat/completions", data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + config["api_key"]})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        data = json.loads(response.read().decode())
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Provider returned no choices")
    return {"content": choices[0]["message"]["content"], "usage": data.get("usage") or {},
            "model": data.get("model") or model, "provider": config["provider"],
            "response_id": data.get("id")}


def chat(config, model, messages, temperature=0.2, max_tokens=1024, timeout=60.0):
    """Backward-compatible content-only entry point."""
    return chat_with_usage(config, model, messages, temperature, max_tokens, timeout)["content"]
