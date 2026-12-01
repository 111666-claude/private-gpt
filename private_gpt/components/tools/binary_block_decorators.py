import asyncio
import functools
import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, ParamSpec, Protocol, runtime_checkable

from pydantic import BaseModel

from private_gpt.chat.input_models import BlobVisibilityMode
from private_gpt.components.storage.s3_helper import S3Helper
from private_gpt.di import get_global_injector
from private_gpt.events.models import AudioBlock, BinaryBlock, ImageBlock
from private_gpt.events.models._content_blocks import (
    Base64AudioSource,
    Base64BinarySource,
    Base64ImageSource,
    URIBinarySource,
    URLSource,
)
from private_gpt.settings.settings import settings

logger = logging.getLogger(__name__)

P = ParamSpec("P")

# Media blocks that carry an embedded base64 payload and can be uploaded.
MediaBlock = ImageBlock | AudioBlock | BinaryBlock

# Source shapes accepted by those blocks (base64 payloads or resolved URIs).
Base64MediaSource = Base64ImageSource | Base64AudioSource | Base64BinarySource
URIMediaSource = URLSource | URIBinarySource


@runtime_checkable
class MediaStorage(Protocol):
    """Storage surface used by the visibility resolver (S3Helper-compatible)."""

    def upload_file_to_s3(
        self,
        *,
        filename: str,
        bytes_data: bytes,
        bucket_name: str,
        object_name: str | None = ...,
        mime_type: str | None = ...,
    ) -> str: ...

    def generate_presigned_download_url(
        self, uri: str, expiration: int = 3600
    ) -> str: ...


def auto_resolve_media_blocks(
    enabled: bool = True,
    raise_on_error: bool = False,
    blob_visibility: BlobVisibilityMode = BlobVisibilityMode.BINARY,
    s3_helper: MediaStorage | None = None,
) -> Callable[[Callable[P, Awaitable[list[Any]]]], Callable[P, Awaitable[list[Any]]]]:
    """Decorator to automatically resolve media blocks based on blob_visibility.

    Modifies blocks in-place to avoid breaking serialization. The whole block
    tree returned by the wrapped tool is walked, so media nested inside
    ``ToolResultBlock.content`` (or deeper containers such as TLDR / document
    payloads) is resolved with the same rules as top-level blocks.

    Args:
        enabled: Enable or disable automatic resolution
        raise_on_error: Raise exceptions or log warnings on errors. When
            false (the default), a failing media block is logged and left
            untouched while every other block is still resolved. When true,
            the first failure is re-raised after the whole tree has been
            visited.
        blob_visibility: Mode to determine how to handle media data
        s3_helper: Optional storage client (mainly for tests). When omitted
            the global injector's ``S3Helper`` is used.
    """

    def decorator(
        func: Callable[P, Awaitable[list[Any]]],
    ) -> Callable[P, Awaitable[list[Any]]]:
        if not enabled:
            return func

        @functools.wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> list[Any]:
            # Execute the original function
            result = await func(*args, **kwargs)

            # If blob_visibility is BINARY, no transformation needed
            if blob_visibility == BlobVisibilityMode.BINARY:
                return result

            try:
                await resolve_media_tree(
                    result,
                    blob_visibility=blob_visibility,
                    s3_helper=s3_helper,
                    raise_on_error=raise_on_error,
                )
                return result

            except Exception as e:
                if raise_on_error:
                    raise
                logger.warning(
                    f"Error transforming media blocks: {e}, returning original result"
                )
                return result

        return async_wrapper

    return decorator


async def resolve_media_tree(
    root: Any,
    *,
    blob_visibility: BlobVisibilityMode,
    s3_helper: MediaStorage | None = None,
    bucket_name: str | None = None,
    raise_on_error: bool = False,
) -> list[BaseException]:
    """Resolve every base64 media block found anywhere in *root*.

    *root* may be a single content block (for example a ``ToolResultBlock``),
    a list/tuple of blocks, or a nested block tree (tool results embed their
    content lists, and TLDR / document blocks embed further blocks).

    Semantics:

    * ``BINARY`` is a complete no-op: no storage access and no mutation.
    * ``PUBLIC`` uploads base64 media and rewrites its source to a presigned
      public URL.
    * ``INTERNAL`` (the private/PRIVATE mode) uploads and rewrites to the
      private ``s3://`` URI without minting a public URL.
    * Media whose source is already a URI/URL is never uploaded again.
    * Each media block is resolved independently: a failure on one block is
      recorded, logged and leaves that block's original payload in place; all
      other blocks are still processed.

    Returns the exceptions caught per block (empty on full success). When
    ``raise_on_error`` is true and at least one block failed, the first
    exception is raised after the traversal completes.
    """
    if blob_visibility == BlobVisibilityMode.BINARY:
        return []

    errors: list[BaseException] = []
    seen_models: set[int] = set()

    async def walk(node: Any) -> None:
        if node is None or isinstance(node, (str, bytes, bytearray, bool, int, float)):
            return

        if isinstance(node, BaseModel):
            node_id = id(node)
            if node_id in seen_models:
                # Shared instance: its subtree was (or is being) visited.
                return
            seen_models.add(node_id)

            if isinstance(node, MediaBlock):
                try:
                    await _resolve_media_block(
                        node,
                        blob_visibility=blob_visibility,
                        s3_helper=s3_helper,
                        bucket_name=bucket_name,
                    )
                except Exception as exc:
                    errors.append(exc)
                    logger.warning(
                        "Failed to resolve media block %s: %s; "
                        "leaving its original payload in place",
                        type(node).__name__,
                        exc,
                    )
                return

            # Generic descent through pydantic block containers. Typed block
            # fields (ToolResultBlock.content, TLDRBlock.content,
            # DocumentBlock source content, ...) are visited by field name, so
            # any nesting depth is covered without enumerating every block.
            for field_name in type(node).model_fields:
                try:
                    value = getattr(node, field_name, None)
                except Exception:
                    continue
                await walk(value)

            # Blocks configured with extra="allow" may carry additional nested
            # payloads outside the declared fields.
            extra = getattr(node, "__pydantic_extra__", None)
            if isinstance(extra, dict):
                for value in extra.values():
                    await walk(value)
            return

        if isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
            for child in node:
                await walk(child)
            return

        if isinstance(node, dict):
            for value in node.values():
                await walk(value)

    await walk(root)

    if raise_on_error and errors:
        raise errors[0]
    return errors


async def _resolve_media_block(
    block: MediaBlock,
    *,
    blob_visibility: BlobVisibilityMode,
    s3_helper: MediaStorage | None,
    bucket_name: str | None,
) -> None:
    """Upload one media block's base64 payload and rewrite its source.

    Raises on any failure so the caller can isolate the block. The source is
    only replaced after the upload (and, for PUBLIC, URL signing) succeeds, so
    a failed block never points at a half-created storage reference.
    """
    source = block.source

    # Already backed by a URI/URL (http(s), s3://, ...): the reference is
    # resolved, so uploading again would create a duplicate object.
    if isinstance(source, URIMediaSource):
        return

    if not isinstance(source, Base64MediaSource):
        raise ValueError("Media block must contain base64 data before upload")
    if not source.data:
        raise ValueError("Media block must contain base64 data before upload")

    storage: MediaStorage = s3_helper or get_global_injector().get(S3Helper)
    target_bucket = bucket_name or settings().s3.temporary_bucket_name

    mime_type = source.media_type or "application/octet-stream"
    filename = getattr(block, "filename", None) or _generate_filename(mime_type)
    if isinstance(block, BinaryBlock) and block.filename is None:
        # BinaryBlock carries a user-visible filename; keep the generated one
        # on the block so serialization still names the artifact. Image/Audio
        # blocks have no filename field and only use the name for the upload.
        block.filename = filename

    object_name = str(uuid.uuid4())
    bytes_data = _extract_bytes_from_data(source.data)

    # Upload to S3 (blocking boto calls run in a worker thread).
    s3_url = await asyncio.to_thread(
        storage.upload_file_to_s3,
        filename=filename,
        bytes_data=bytes_data,
        bucket_name=target_bucket,
        object_name=object_name,
        mime_type=mime_type,
    )

    # PUBLIC exposes a signed public URL; INTERNAL/PRIVATE keeps the private
    # s3:// URI and never mints a public link.
    if blob_visibility == BlobVisibilityMode.PUBLIC:
        url = await asyncio.to_thread(
            storage.generate_presigned_download_url,
            s3_url,
        )
    else:
        url = s3_url

    # Replace the source with the URI shape matching this block's source
    # union (URLSource for image/audio, URIBinarySource for arbitrary binary).
    if isinstance(block, (ImageBlock, AudioBlock)):
        block.source = URLSource(type="url", url=url)
    else:
        block.source = URIBinarySource(type="url", url=url)


async def _transform_media_block_inplace(
    block: BinaryBlock,
    blob_visibility: BlobVisibilityMode,
    raise_on_error: bool = False,
    *,
    s3_helper: MediaStorage | None = None,
    bucket_name: str | None = None,
) -> None:
    """Transform a media block IN PLACE based on visibility mode.

    Backward-compatible single-block entry point. New callers should use
    :func:`resolve_media_tree`, which also covers nested tool-result media and
    isolates per-block failures.

    Modifies the block's source directly to preserve type and serialization.

    Args:
        block: The block to transform (must have source and optional filename attrs)
        blob_visibility: The visibility mode (PUBLIC or PRIVATE/INTERNAL)
        raise_on_error: Whether to raise on errors or log and skip
        s3_helper: Optional storage client (defaults to the global injector)
        bucket_name: Optional bucket override (defaults to settings)
    """
    try:
        await _resolve_media_block(
            block,
            blob_visibility=blob_visibility,
            s3_helper=s3_helper,
            bucket_name=bucket_name,
        )
    except Exception as e:
        if raise_on_error:
            raise
        logger.warning(
            f"Failed to transform block {type(block).__name__}: {e}, skipping"
        )


def _is_url(data: str) -> bool:
    """Check if data is already a URL."""
    return isinstance(data, str) and (
        data.startswith("http") or data.startswith("s3://")
    )


def _generate_filename(mime_type: str) -> str:
    """Generate a filename based on MIME type."""
    extension = _get_extension(mime_type)
    return f"{uuid.uuid4()}.{extension}"


def _extract_bytes_from_data(data: str) -> bytes:
    """Extract bytes from base64-encoded or string data."""
    import base64

    try:
        # Try to decode as base64 first
        return base64.b64decode(data)
    except Exception:
        # If it fails, encode as UTF-8
        if isinstance(data, str):
            return data.encode("utf-8")
        elif isinstance(data, bytes):
            return data
        else:
            return str(data).encode("utf-8")


def _get_extension(mime_type: str) -> str:
    """Get file extension from MIME type."""
    mime_map = {
        # Text formats
        "text/csv": "csv",
        "application/json": "json",
        "text/plain": "txt",
        # Documents
        "application/pdf": "pdf",
        # Images
        "image/png": "png",
        "image/jpeg": "jpg",
        "image/gif": "gif",
        "image/webp": "webp",
        # Audio
        "audio/mpeg": "mp3",
        "audio/wav": "wav",
        "audio/ogg": "ogg",
        "audio/mp4": "m4a",
        "audio/webm": "webm",
    }
    return mime_map.get(mime_type, "bin")
