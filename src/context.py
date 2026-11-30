"""Offline context estimates and deterministic packing of whole Blocks."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Protocol

from .paper_loader import Block
from .run_files import RunError
from .validation import JsonObject

# Planning assumption for tokens from provider-added chat template text.
DEFAULT_FRAMING_ALLOWANCE_TOKENS = 256


class TokenCounter(Protocol):
    @property
    def method(self) -> str: ...

    def count(self, body: bytes) -> int: ...


@dataclass(frozen=True)
class ContextBudget:
    """Preflight estimate. Actual usage comes from the provider response."""

    method: str
    limit_tokens: int
    input_tokens: int
    reserved_output_tokens: int

    @property
    def fits(self) -> bool:
        return self.input_tokens + self.reserved_output_tokens <= self.limit_tokens


class Utf8ByteCounter:
    method = "utf8_byte_estimate"

    def count(self, body: bytes) -> int:
        return len(body)


class LocalTokenizerCounter:
    """Estimate tokens from the request JSON before provider template rendering."""

    method = "local_tokenizer_estimate"

    def __init__(self, path: Path, expected_sha256: str) -> None:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise RunError(path, "context_tokenizer_missing") from None
        except OSError:
            raise RunError(path, "invalid_context_tokenizer_file") from None
        if sha256(data).hexdigest() != expected_sha256:
            raise RunError(path, "context_tokenizer_sha256_mismatch")
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise RunError(path, "context_tokenizers_dependency_missing") from None
        try:
            self._tokenizer = Tokenizer.from_str(data.decode("utf-8"))
        except Exception:  # noqa: BLE001 - tokenizers raises bare Exception for invalid files.
            raise RunError(path, "invalid_context_tokenizer_file") from None
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def count(self, body: bytes) -> int:
        return len(
            self._tokenizer.encode(body.decode("utf-8"), add_special_tokens=False).ids
        )


def block_payload(blocks: Sequence[Block]) -> list[JsonObject]:
    """Serialize the explicit model-facing Block fields in their supplied order."""
    return [
        {
            "bid": block.bid,
            "kind": block.kind,
            "text": block.text,
            "section": block.section,
            "page": block.page,
            "label": block.label,
        }
        for block in blocks
    ]


def select_blocks(
    blocks: tuple[Block, ...],
    fits: Callable[[tuple[Block, ...]], bool],
    *,
    priority_bids: Iterable[str],
    pinned_bids: frozenset[str],
) -> tuple[Block, ...]:
    """Start with preflighted pins, then try priority and document order."""
    bids = {block.bid: block for block in blocks}
    chosen = set(pinned_bids)
    for bid in dict.fromkeys((*priority_bids, *bids)):
        if bid in chosen or bid not in bids:
            continue
        trial = tuple(
            block for block in blocks if block.bid in chosen or block.bid == bid
        )
        if fits(trial):
            chosen.add(bid)
    return tuple(block for block in blocks if block.bid in chosen)
