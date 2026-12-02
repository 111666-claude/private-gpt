"""Content and processing fingerprints for ingestion deduplication.

A re-ingestion of an artifact can be served from the existing index only when
*both* dimensions are unchanged:

- ``content_fingerprint``: identity of the uploaded bytes (the file hash).
- ``processing_fingerprint``: identity of everything that turns those bytes
  into stored vectors (reader selection, splitting/chunking parameters and
  the models used for parsing and embedding).

The combined :func:`build_ingestion_fingerprint` is stored on every node once
an ingestion has fully succeeded. It is never written by a failed attempt, so
a partial/failed ingestion cannot poison later cache lookups.
"""

import hashlib
import json
from typing import Any

# Bumped only when the fingerprint computation itself changes in a way that
# invalidates fingerprints stored by previous versions.
FINGERPRINT_VERSION = "v1"


def _stable_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def build_content_fingerprint(file_hash: str | None) -> str | None:
    """Fingerprint of the raw artifact content."""
    if not file_hash:
        return None
    digest = hashlib.sha256(file_hash.encode("utf-8")).hexdigest()
    return f"content-{FINGERPRINT_VERSION}-{digest}"


def build_processing_fingerprint(processing_config: dict[str, Any]) -> str:
    """Fingerprint of the processing configuration.

    ``processing_config`` must capture every setting that affects the parsed
    nodes or their embeddings (reader mode, chunking, model aliases, ...).
    """
    payload = {
        "version": FINGERPRINT_VERSION,
        "config": processing_config,
    }
    digest = hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()
    return f"proc-{FINGERPRINT_VERSION}-{digest}"


def build_ingestion_fingerprint(
    file_hash: str | None, processing_config: dict[str, Any]
) -> str | None:
    """Combined fingerprint of content plus processing configuration.

    Returns ``None`` when the content has no computable hash: without a
    content identity there is nothing safe to cache against.
    """
    content_fingerprint = build_content_fingerprint(file_hash)
    if content_fingerprint is None:
        return None
    processing_fingerprint = build_processing_fingerprint(processing_config)
    digest = hashlib.sha256(
        f"{content_fingerprint}:{processing_fingerprint}".encode()
    ).hexdigest()
    return f"ingest-{FINGERPRINT_VERSION}-{digest}"
