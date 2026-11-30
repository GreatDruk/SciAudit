"""Shared settings and CLI overrides for verification runs."""

import argparse
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from decimal import Decimal
from pathlib import Path

from .retrieval import RetrievalConfig
from .run_files import RunError
from .validation import DataValidationError, parse_json_object


@dataclass(frozen=True)
class Config:
    method: str
    backend: str = "fake"
    model: str | None = "fake"
    temperature: float = 0.0
    max_tokens: int = 1024
    context_budget_tokens: int = 32768
    seed: int | None = None
    response_format_json: bool = True
    split: str = "synthetic"
    retrieval: RetrievalConfig = dataclass_field(
        default_factory=lambda: RetrievalConfig(local_files_only=True)
    )


def resolve_config(args: argparse.Namespace) -> Config:
    """Resolve defaults, JSON config, then explicit CLI overrides."""
    data = {}
    if args.config is not None:
        try:
            data = parse_json_object(
                args.config.read_text(encoding="utf-8"), location=str(args.config)
            ).data
        except (DataValidationError, UnicodeDecodeError):
            raise RunError(args.config, "invalid_config_json") from None
    retrieval = data.pop("retrieval", {})
    if not isinstance(retrieval, dict):
        raise TypeError("retrieval config must be a JSON object")
    retrieval.setdefault("local_files_only", True)
    if retrieval.get("cache_dir") is not None:
        retrieval["cache_dir"] = Path(retrieval["cache_dir"])
    for field in ("rerank", "expand", "local_files_only"):
        if field in retrieval and type(retrieval[field]) is not bool:
            raise ValueError(f"retrieval.{field} must be a boolean")
    retrieval = {
        key: float(value) if isinstance(value, Decimal) else value
        for key, value in retrieval.items()
    }
    if args.retrieval is not None:
        retrieval["mode"] = args.retrieval
    if args.top_k is not None:
        retrieval["top_k"] = args.top_k
    for field in (
        "method",
        "backend",
        "model",
        "split",
        "temperature",
        "max_tokens",
        "context_budget_tokens",
        "seed",
    ):
        value = getattr(args, field)
        if value is not None:
            data[field] = value
    if isinstance(data.get("temperature"), Decimal):
        data["temperature"] = float(data["temperature"])
    data.setdefault("model", "fake" if data.get("backend", "fake") == "fake" else None)
    config = Config(**data, retrieval=RetrievalConfig(**retrieval))
    for field in ("max_tokens", "context_budget_tokens"):
        value = getattr(config, field)
        if type(value) is not int or value < 1:
            raise ValueError(f"{field} must be a positive integer")
    if config.seed is not None and type(config.seed) is not int:
        raise ValueError("seed must be an integer")
    if type(config.temperature) not in (int, float) or not 0 <= config.temperature <= 2:
        raise ValueError("temperature must be in [0, 2]")
    if config.retrieval.top_k < 1:
        raise ValueError("top_k must be positive")
    if type(config.response_format_json) is not bool:
        raise ValueError("response_format_json must be a boolean")
    return config
