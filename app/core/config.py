from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    llm_provider: Literal["azure_openai", "gemini"] = Field(
        default="azure_openai",
        alias="LLM_PROVIDER",
    )

    azure_openai_api_key: str = Field(default="", alias="AZURE_OPENAI_API_KEY")
    azure_openai_endpoint: str = Field(default="", alias="AZURE_OPENAI_ENDPOINT")
    azure_openai_api_version: str = Field(
        default="2024-10-21",
        alias="AZURE_OPENAI_API_VERSION",
    )
    azure_openai_chat_deployment: str = Field(
        default="",
        alias="AZURE_OPENAI_CHAT_DEPLOYMENT",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.0-flash-lite", alias="GEMINI_MODEL")

    default_llm_temperature: float = Field(
        default=0.0,
        alias="DEFAULT_LLM_TEMPERATURE",
    )
    default_llm_max_tokens: int = Field(
        default=1200,
        alias="DEFAULT_LLM_MAX_TOKENS",
    )

    eval_data_dir: Path = Field(default=Path("data/evals"), alias="EVAL_DATA_DIR")
    output_dir: Path = Field(default=Path("data/evals/results"), alias="OUTPUT_DIR")

    retrieval_precision_k: int = Field(default=5, alias="RETRIEVAL_PRECISION_K")
    retrieval_recall_k: int = Field(default=5, alias="RETRIEVAL_RECALL_K")
    weak_grounding_threshold: float = Field(
        default=0.5,
        alias="WEAK_GROUNDING_THRESHOLD",
    )
    minimum_citation_coverage: float = Field(
        default=0.8,
        alias="MINIMUM_CITATION_COVERAGE",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def results_dir(self) -> Path:
        return self.output_dir

    def ensure_directories(self) -> None:
        self.eval_data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
