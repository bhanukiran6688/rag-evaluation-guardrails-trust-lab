from app.core.config import Settings, get_settings
from app.providers.azure_openai_provider import AzureOpenAIProvider
from app.providers.base import LLMProvider
from app.providers.gemini_provider import GeminiProvider


def get_provider(settings: Settings | None = None) -> LLMProvider:
    active_settings = settings or get_settings()

    if active_settings.llm_provider == "azure_openai":
        return AzureOpenAIProvider(active_settings)

    if active_settings.llm_provider == "gemini":
        return GeminiProvider(active_settings)

    raise ValueError(f"Unsupported provider: {active_settings.llm_provider}")
