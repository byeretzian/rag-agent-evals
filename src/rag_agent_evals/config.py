"""Runtime settings, read from environment variables (or a .env file).

Every knob that the evals compare - chunking, retrieval depth, models - lives here so a
run can be described completely by one Settings object and logged to MLflow as params.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # LLMs, as "provider:model" strings understood by langchain's init_chat_model.
    answer_model: str = "anthropic:claude-opus-5-5"
    grader_model: str = "anthropic:claude-haiku-5-5"
    judge_model: str = "anthropic:claude-opus-5-5"

    # Chunking and retrieval.
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 5
    max_rewrites: int = 1

    # Storage.
    data_dir: Path = PROJECT_ROOT / "data"
    chroma_dir: Path = PROJECT_ROOT / ".chroma"
    mlflow_tracking_uri: str = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    mlflow_experiment: str = "rag-agent-evals"

    @property
    def collection_name(self) -> str:
        """One Chroma collection per chunking config, so configs can be compared side by side."""
        return f"mbdocs_cs{self.chunk_size}_ov{self.chunk_overlap}"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    def as_params(self) -> dict[str, str | int]:
        return {
            "answer_model": self.answer_model,
            "grader_model": self.grader_model,
            "judge_model": self.judge_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "max_rewrites": self.max_rewrites,
        }
