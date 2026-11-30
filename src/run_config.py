"""Settings and provenance for verification runs."""

import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from hashlib import sha256
from pathlib import Path

from .approval import APPROVALS, MANIFEST, ORIGINAL_INPUTS
from .context import (
    DEFAULT_FRAMING_ALLOWANCE_TOKENS,
    LocalTokenizerCounter,
    TokenCounter,
    Utf8ByteCounter,
)
from .llm import Completion, RunOutcome
from .paper_loader import PaperInput
from .retrieval import RetrievalConfig
from .retrieval_dense import E5_REVISION
from .routing import PAPER_SOURCES
from .run_files import ROOT, fingerprint
from .validation import Schemas


@dataclass(frozen=True)
class Config:
    method: str
    backend: str = "fake"
    model: str | None = "fake"
    temperature: float = 0.0
    max_tokens: int = 1024
    context_budget_tokens: int = 32768
    # Maximum validated Claim Analysis subqueries passed to one retrieval call.
    agent_max_queries: int = 4
    # Run the Self-check stage after Verification.
    self_check: bool = True
    iterative_retrieval: bool = True
    agent_max_iterations: int = 1
    agent_max_content_calls: int = 5
    # Assumed cost of the provider-added chat template.
    framing_allowance_tokens: int = DEFAULT_FRAMING_ALLOWANCE_TOKENS
    tokenizer_path: Path | None = None
    tokenizer_sha256: str | None = None
    seed: int | None = None
    response_format_json: bool = True
    split: str = "synthetic"
    base_url: str | None = None
    api_key_env: str = "SCIAUDIT_API_KEY"
    timeout_s: float = 60.0
    retries: int = 2
    supports_seed: bool = False
    supports_json_mode: bool = True
    allow_json_fallback: bool = False
    provider_approved: bool = False
    model_approved: bool = False
    frozen_identity: Mapping[str, object] | None = None
    manifest: Path | None = None
    approvals: Path | None = None
    retrieval: RetrievalConfig = dataclass_field(
        default_factory=lambda: RetrievalConfig(local_files_only=True)
    )

    def __post_init__(self) -> None:
        if type(self.agent_max_queries) is not int or self.agent_max_queries < 1:
            raise ValueError("agent_max_queries must be a positive integer")
        if type(self.self_check) is not bool:
            raise ValueError("self_check must be a boolean")
        if type(self.iterative_retrieval) is not bool:
            raise ValueError("iterative_retrieval must be a boolean")
        for name in ("agent_max_iterations", "agent_max_content_calls"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.agent_max_iterations > 1:
            raise ValueError("agent_max_iterations must be 0 or 1")
        if type(self.framing_allowance_tokens) is not int or self.framing_allowance_tokens < 0:
            raise ValueError("framing_allowance_tokens must be a nonnegative integer")
        if self.frozen_identity is not None and not isinstance(self.frozen_identity, Mapping):
            raise ValueError("frozen_identity must be a JSON object")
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
        return Utf8ByteCounter.method if self.tokenizer_path is None else LocalTokenizerCounter.method

    def context_counter(self) -> TokenCounter:
        if self.tokenizer_path is None:
            return Utf8ByteCounter()
        assert self.tokenizer_sha256 is not None
        return LocalTokenizerCounter(self.tokenizer_path, self.tokenizer_sha256.lower())

    def snapshot(self) -> dict:
        """Record the resolved requested settings without local paths."""
        settings = asdict(self)
        for name in (
            "tokenizer_path",
            "frozen_identity",
            "manifest",
            "approvals",
        ):
            del settings[name]
        del settings["retrieval"]["cache_dir"]
        if self.tokenizer_sha256 is not None:
            settings["tokenizer_sha256"] = self.tokenizer_sha256.lower()
        settings["context_counter_method"] = self.context_counter_method
        return settings

    def effective_snapshot(self) -> dict:
        settings = self.snapshot()
        if self.method == "baseline":
            from .baseline import _baseline_retriever

            fallback = _baseline_retriever().config
            keys = ("mode", "k1", "b", "metadata_weight", "rerank", "expand")
            settings["retrieval"] = {
                **{key: getattr(fallback, key) for key in keys},
                "top_k": "paper_block_count",
            }
        return settings


@dataclass(frozen=True)
class AlgorithmIdentity:
    source_sha256: dict[str, str]
    prompt_sha256: dict[str, str]
    config_sha256: str
    e5_revision: str

    @property
    def fingerprint(self) -> str:
        return fingerprint(asdict(self))


@dataclass(frozen=True)
class RunIdentity:
    algorithm: AlgorithmIdentity
    inputs_sha256: str
    papers_lock_sha256: str
    split: str
    seed: int | None
    selected_papers: tuple[dict[str, str], ...]

    @property
    def fingerprint(self) -> str:
        return fingerprint(asdict(self))


@dataclass(frozen=True)
class Method:
    handler: Callable[[PaperInput, Completion, Schemas], RunOutcome]
    sources: tuple[str, ...]
    prompts: Mapping[str, str]


SHARED_SOURCES = (
    "src/mistral_metadata.py",
    "run.py",
    "src/run_config.py",
    "src/run_files.py",
    "src/run_store.py",
    "src/run_claims.py",
    "src/routing.py",
    "src/approval.py",
    "src/llm.py",
    "src/context.py",
    "src/paper_loader.py",
    "src/validation.py",
    "schemas/claim_input.schema.json",
    "schemas/paper.schema.json",
    "schemas/prediction.schema.json",
)


def git_revision(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            capture_output=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.decode("ascii", errors="replace").strip()
    return commit if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit) else None


def build_identity(
    config: Config,
    inputs: bytes,
    *,
    method: Method,
    examples: Sequence[PaperInput] = (),
    effective_settings: Mapping[str, object] | None = None,
) -> RunIdentity:
    settings = dict(config.effective_snapshot() if effective_settings is None else effective_settings)
    del settings["split"], settings["seed"]
    selected = {}
    for claim, paper in ((row.claim, row.paper) for row in examples):
        key = (claim.article_path, paper.paper_id)
        selected[key] = {
            "article_path": claim.article_path,
            "paper_id": paper.paper_id,
            "sha256": fingerprint(
                {
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "blocks": [asdict(block) for block in paper.blocks],
                    "source": asdict(paper.source) if paper.source is not None else None,
                }
            ),
        }
    return RunIdentity(
        algorithm=AlgorithmIdentity(
            source_sha256={
                name: sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for name in (*SHARED_SOURCES, *method.sources)
            },
            prompt_sha256={
                name: sha256(prompt.encode("utf-8")).hexdigest() for name, prompt in method.prompts.items()
            },
            config_sha256=fingerprint(settings),
            e5_revision=E5_REVISION,
        ),
        inputs_sha256=sha256(inputs).hexdigest(),
        papers_lock_sha256=sha256((ROOT / "data/papers/papers.lock").read_bytes()).hexdigest(),
        split=config.split,
        seed=config.seed,
        selected_papers=tuple(selected[key] for key in sorted(selected)),
    )


def trust_roots(config: Config) -> dict[str, dict[str, str | None]]:
    """Record every frozen or configured file that grants a run its trust."""
    if config.split == "synthetic":
        return {}
    files = {
        "originals": ORIGINAL_INPUTS,
        "paper_sources": tuple(ROOT / name for name in PAPER_SOURCES),
        "manifest": (config.manifest or MANIFEST,),
        "approvals": (config.approvals or APPROVALS,),
    }

    def recorded(path: Path) -> tuple[str, str | None]:
        resolved = path.resolve()
        name = (
            str(resolved.relative_to(ROOT))
            if resolved.is_relative_to(ROOT)
            else str(resolved)
        )
        digest = sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        return name, digest

    return {kind: dict(map(recorded, paths)) for kind, paths in files.items()}


def build_provenance(config, inputs, snapshot, method, examples):
    settings = config.snapshot()
    effective = config.effective_snapshot()
    identity = build_identity(
        config, snapshot, method=method, examples=examples, effective_settings=effective
    )
    return {
        "method": config.method,
        "backend": config.backend,
        "input": str(inputs),
        "trust_roots": trust_roots(config),
        "config": settings,
        "effective_config": effective,
        "identity": asdict(identity),
        "code_revision": git_revision(ROOT),
        "config_sha256": fingerprint(settings),
        "algorithm_fingerprint": identity.algorithm.fingerprint,
        "run_fingerprint": identity.fingerprint,
    }
