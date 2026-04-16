from google import genai
from google.genai.types import GenerateContentConfig

from app.core.config import Settings
from app.providers.base import LLMProvider, ProviderResponse


class GeminiProvider(LLMProvider):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResponse:
        config = GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=(
                temperature
                if temperature is not None
                else self.settings.default_llm_temperature
            ),
            max_output_tokens=(
                max_tokens
                if max_tokens is not None
                else self.settings.default_llm_max_tokens
            ),
        )

        response = self.client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
            config=config,
        )

        usage = {}
        usage_metadata = getattr(response, "usage_metadata", None)

        if usage_metadata is not None:
            usage = {
                "prompt_tokens": getattr(usage_metadata, "prompt_token_count", 0) or 0,
                "completion_tokens": getattr(
                    usage_metadata,
                    "candidates_token_count",
                    0,
                )
                or 0,
                "total_tokens": getattr(usage_metadata, "total_token_count", 0) or 0,
            }

        return ProviderResponse(
            text=response.text or "",
            raw=response.model_dump(),
            model_name=self.settings.gemini_model,
            usage=usage,
        )
    