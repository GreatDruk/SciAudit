"""Human approvals and frozen identity checks.

Variant approval record, one JSON object per line in an approvals JSONL file
written by ticket 10 and read by the run, report and checker paths::

    {"variant_instance_id": "...", "transformation": "claim_paraphrase",
     "author": "student_01", "reviewer": "student_02",
     "checked_by": "student_02", "input_sha256": "<64 hex>",
     "paper_sha256": "<64 hex>"}

``transformation`` is optional and must agree with the manifest when present.
Unknown extra keys do not grant eligibility; both digests and the independent
review remain mandatory.

``input_sha256`` is the canonical fingerprint of the exact variant input
record; ``paper_sha256`` is the SHA-256 of the exact Paper bytes. The reviewer
must differ from the author and equal the manifest's ``checked_by``. No CLI
flag can substitute for this record.

Frozen control record, an object in the run config (or ``--frozen-identity``)::

    {"algorithm_fingerprint": "<64 hex>", "papers_lock_sha256": "<64 hex>",
     "model": "...", "seed": 42}

The algorithm fingerprint covers code, prompts, resolved settings and model.
``seed`` is required when the run sends one. ``provider`` is optional.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .run_files import ROOT, fingerprint
from .validation import DataValidationError, Record, read_records

VARIANT_TRANSFORMATIONS = {"claim_paraphrase", "article_format"}
APPROVAL_KEYS = {
    "variant_instance_id",
    "author",
    "reviewer",
    "checked_by",
    "input_sha256",
    "paper_sha256",
}
ORIGINAL_INPUTS = (
    ROOT / "data/submission/inputs.jsonl",
    ROOT / "data/examples/inputs.jsonl",
)
MANIFEST = ROOT / "data/robustness/manifest.jsonl"
APPROVALS = ROOT / "data/robustness/approvals.jsonl"


class ApprovalError(DataValidationError):
    """An approval failure whose message contains only a location and code."""

    def __init__(self, location: str | Path, code: str) -> None:
        self.location, self.code = str(location), code
        super().__init__(f"{self.location}: {code}")


@dataclass(frozen=True)
class VariantApproval:
    variant_instance_id: str
    transformation: str | None
    author: str
    reviewer: str
    checked_by: str
    input_sha256: str
    paper_sha256: str


def _digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value.lower()
    )


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def read_manifest(path: Path) -> dict[str, dict]:
    """Index teacher manifest rows by Variant instance ID."""
    if not path.is_file():
        return {}
    manifest: dict[str, dict] = {}
    for record in read_records(path, jsonl=True):
        variant = record.data.get("variant_instance_id")
        if not _text(variant):
            raise ApprovalError(record.location, "invalid_manifest")
        if variant in manifest:
            raise ApprovalError(record.location, "duplicate_variant")
        manifest[variant] = record.data
    return manifest


def read_approvals(path: Path) -> dict[str, VariantApproval]:
    """Read the separate human approval records."""
    if not path.is_file():
        return {}
    approvals: dict[str, VariantApproval] = {}
    for record in read_records(path, jsonl=True):
        data = record.data
        if not APPROVAL_KEYS <= data.keys() or not all(
            _text(data[key]) for key in APPROVAL_KEYS - {"input_sha256", "paper_sha256"}
        ):
            raise ApprovalError(record.location, "invalid_approval")
        if not _digest(data["input_sha256"]) or not _digest(data["paper_sha256"]):
            raise ApprovalError(record.location, "invalid_approval")
        approval = VariantApproval(
            data["variant_instance_id"],
            data.get("transformation"),
            data["author"],
            data["reviewer"],
            data["checked_by"],
            data["input_sha256"].lower(),
            data["paper_sha256"].lower(),
        )
        if approval.variant_instance_id in approvals:
            raise ApprovalError(record.location, "duplicate_approval")
        approvals[approval.variant_instance_id] = approval
    return approvals


def original_identities(paths: Iterable[Path]) -> dict[str, str]:
    """Map trusted original instance IDs to their exact record fingerprints."""
    originals: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            continue
        for record in read_records(path, jsonl=True):
            instance_id = record.data.get("instance_id")
            if not _text(instance_id):
                raise ApprovalError(record.location, "invalid_original")
            if instance_id in originals:
                raise ApprovalError(record.location, "duplicate_original")
            originals[instance_id] = fingerprint(record.data)
    return originals


def verify_input(
    record: Record,
    *,
    originals: Mapping[str, str],
    manifest: Mapping[str, Mapping],
    approvals: Mapping[str, VariantApproval],
) -> str | None:
    """Return the approved Paper digest, or ``None`` for a trusted original."""
    instance_id = record.data.get("instance_id")
    if not _text(instance_id):
        raise ApprovalError(record.location, "unroutable_input")
    digest = fingerprint(record.data)
    trusted = originals.get(instance_id)
    if trusted is not None:
        if digest != trusted:
            raise ApprovalError(record.location, "original_record_changed")
        return None

    manifest_row = manifest.get(instance_id)
    if manifest_row is None:
        raise ApprovalError(record.location, "unregistered_input")
    approval = approvals.get(instance_id)
    if approval is None:
        raise ApprovalError(record.location, "approval_missing")
    if manifest_row.get("semantic_equivalence_checked") is not True:
        raise ApprovalError(record.location, "unconfirmed_variant")
    if approval.author == approval.reviewer:
        raise ApprovalError(record.location, "self_review")
    if approval.reviewer != approval.checked_by or not _text(
        manifest_row.get("checked_by")
    ):
        raise ApprovalError(record.location, "checked_by_mismatch")
    if manifest_row.get("checked_by") != approval.reviewer:
        raise ApprovalError(record.location, "reviewer_mismatch")
    transformation = approval.transformation or manifest_row.get("transformation")
    if (
        transformation not in VARIANT_TRANSFORMATIONS
        or manifest_row.get("transformation") != transformation
        or not _text(manifest_row.get("source_instance_id"))
        or manifest_row.get("source_instance_id") not in originals
    ):
        raise ApprovalError(record.location, "manifest_mismatch")
    if digest != approval.input_sha256:
        raise ApprovalError(record.location, "input_digest_mismatch")
    return approval.paper_sha256


def verify_paper(paper_path: Path, raw: bytes, expected_sha256: str | None) -> None:
    if expected_sha256 is not None and sha256(raw).hexdigest() != expected_sha256:
        raise ApprovalError(paper_path, "paper_digest_mismatch")


def _frozen_record(frozen):
    if isinstance(frozen, Mapping) and {"identity", "config"} <= frozen.keys():
        identity, settings = frozen["identity"], frozen["config"]
        if not isinstance(identity, Mapping) or not isinstance(settings, Mapping):
            return frozen
        record = {
            "algorithm_fingerprint": frozen.get("algorithm_fingerprint"),
            "papers_lock_sha256": identity.get("papers_lock_sha256"),
            "model": settings.get("model"),
        }
        if settings.get("seed") is not None:
            record["seed"] = settings["seed"]
        if settings.get("backend") is not None:
            record["provider"] = settings["backend"]
        return record
    if isinstance(frozen, Mapping) and "fingerprint" in frozen:
        return {**frozen, "algorithm_fingerprint": frozen["fingerprint"]}
    return frozen


def verify_frozen_identity(
    config, method, frozen: Mapping[str, object] | None
) -> None:
    """Require a matching frozen record before control data access.

    A flat record is expected. A completed run manifest (``identity`` plus
    ``config``) and a record using ``fingerprint`` as the algorithm digest are
    also accepted.
    """
    from .run_config import build_identity

    if frozen is None:
        raise ApprovalError("split", "frozen_identity_missing")
    frozen = _frozen_record(frozen)
    if not isinstance(frozen, Mapping):
        raise ApprovalError("split", "frozen_identity_invalid")
    required = {"algorithm_fingerprint", "papers_lock_sha256", "model"}
    if not required <= frozen.keys():
        raise ApprovalError("split", "frozen_identity_missing")
    if config.seed is not None and config.supports_seed and "seed" not in frozen:
        raise ApprovalError("split", "frozen_identity_missing: seed")
    try:
        identity = build_identity(config, b"", method=method)
    except OSError:
        raise ApprovalError("split", "frozen_identity_missing: papers.lock") from None
    expected = {
        "algorithm_fingerprint": identity.algorithm.fingerprint,
        "papers_lock_sha256": identity.papers_lock_sha256,
        "model": config.model,
        "provider": config.backend,
        "seed": config.seed,
    }
    for name in required:
        if frozen.get(name) != expected[name]:
            raise ApprovalError("split", f"frozen_identity_mismatch: {name}")
    for name in ("provider", "seed"):
        if name in frozen and frozen[name] != expected[name]:
            raise ApprovalError("split", f"frozen_identity_mismatch: {name}")
