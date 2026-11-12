from .base import LLMResponse, ModelSettings, Provider

PROVIDERS = ("openai", "anthropic", "gemini", "openai_compat", "mock")

KEY_ENV = {
    "openai": ["OPENAI_API_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY"],
    "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "openai_compat": ["OPENAI_COMPAT_API_KEY", "OPENROUTER_API_KEY"],
    "mock": [],
}


def make_provider(settings: ModelSettings) -> Provider:
    p = settings.provider
    if p == "openai":
        from .openai_p import OpenAIProvider
        return OpenAIProvider(settings)
    if p == "openai_compat":
        from .openai_p import OpenAICompatProvider
        if not settings.base_url:
            raise ValueError("openai_compat needs base_url, e.g. http://localhost:11434/v1 for Ollama")
        return OpenAICompatProvider(settings)
    if p == "anthropic":
        from .anthropic_p import AnthropicProvider
        return AnthropicProvider(settings)
    if p == "gemini":
        from .gemini_p import GeminiProvider
        return GeminiProvider(settings)
    if p == "mock":
        from .mock import MockProvider
        return MockProvider(settings)
    raise ValueError(f"unknown provider {p!r}; choose from {PROVIDERS}")


__all__ = ["LLMResponse", "ModelSettings", "Provider", "PROVIDERS", "KEY_ENV", "make_provider"]
