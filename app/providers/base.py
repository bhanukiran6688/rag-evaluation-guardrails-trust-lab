from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ProviderResponse(BaseModel):
    text: str
    raw: dict[str, Any] = Field(default_factory=dict)
    model_name: str
    usage: dict[str, int | float] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


class LLMProvider(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResponse:
        raise NotImplementedError
    