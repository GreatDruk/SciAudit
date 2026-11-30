"""Shared settings and CLI overrides for verification runs."""

import argparse
import re
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from decimal import Decimal
from pathlib import Path

from .context import (
    DEFAULT_FRAMING_ALLOWANCE_TOKENS,
    LocalTokenizerCounter,
    TokenCounter,
    Utf8ByteCounter,
)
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
    # Assumed cost of the provider-added chat template.
    framing_allowance_tokens: int = DEFAULT_FRAMING_ALLOWANCE_TOKENS
    tokenizer_path: Path | None = None
    tokenizer_sha256: str | None = None
    seed: int | None = None
    response_format_json: bool = True
    split: str = "synthetic"
    retrieval: RetrievalConfig = dataclass_field(
        default_factory=lambda: RetrievalConfig(local_files_only=True)
    )

    def __post_init__(self) -> None:
        if (
            type(self.framing_allowance_tokens) is not int
            or self.framing_allowance_tokens < 0
        ):
            raise ValueError("framing_allowance_tokens must be a nonnegative integer")
        if self.tokenizer_path is None and self.tokenizer_sha256 is None:
            return
        if (
            not isinstance(self.tokenizer_path, Path)
            or not isinstance(self.tokenizer_sha256, str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", self.tokenizer_sha256)
        ):
            raise ValueError("tokenizer_path requires a tokenizer_sha256 digest")

    @property
    def context_counter_method(self) -> str:
        return (
            Utf8ByteCounter.method
            if self.tokenizer_path is None
            else LocalTokenizerCounter.method
        )

    def context_counter(self) -> TokenCounter:
        if self.tokenizer_path is None:
            return Utf8ByteCounter()
        assert self.tokenizer_sha256 is not None
        return LocalTokenizerCounter(self.tokenizer_path, self.tokenizer_sha256.lower())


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
    if data.get("tokenizer_path") is not None:
        if not isinstance(data["tokenizer_path"], str) or not data["tokenizer_path"]:
            raise ValueError("tokenizer_path must be a nonempty path")
        data["tokenizer_path"] = Path(data["tokenizer_path"])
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
