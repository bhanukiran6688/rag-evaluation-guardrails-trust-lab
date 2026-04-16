from openai import AzureOpenAI

from app.core.config import Settings
from app.providers.base import LLMProvider, ProviderResponse


class AzureOpenAIProvider(LLMProvider):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            azure_endpoint=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResponse:
        messages: list[dict[str, str]] = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.settings.azure_openai_chat_deployment,
            messages=messages,
            temperature=(
                temperature
                if temperature is not None
                else self.settings.default_llm_temperature
            ),
            max_tokens=(
                max_tokens
                if max_tokens is not None
                else self.settings.default_llm_max_tokens
            ),
        )

        text = response.choices[0].message.content or ""
        usage = {}

        if response.usage is not None:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens or 0,
                "completion_tokens": response.usage.completion_tokens or 0,
                "total_tokens": response.usage.total_tokens or 0,
            }

        return ProviderResponse(
            text=text,
            raw=response.model_dump(),
            model_name=self.settings.azure_openai_chat_deployment,
            usage=usage,
        )