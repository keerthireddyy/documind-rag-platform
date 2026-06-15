"""Central configuration loaded from environment / .env file."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Providers
    embedding_provider: str = "local"      # local | openai | azure
    llm_provider: str = "extractive"       # extractive | openai | azure | ollama
    vector_store: str = "sqlite"           # sqlite | chroma

    # OpenAI
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    # Azure OpenAI
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-06-01"
    azure_openai_chat_deployment: str = "gpt-4o-mini"
    azure_openai_embed_deployment: str = "text-embedding-3-small"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # App
    database_url: str = "sqlite:///./documind.db"
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    log_level: str = "INFO"
    local_embedding_dim: int = 512


@lru_cache
def get_settings() -> Settings:
    return Settings()
