"""PUBLIC/PRIVATE visibility conversion must cover media inside tool results.

The visibility resolver used to visit only top-level ``BinaryBlock`` entries of
a tool's return list. When an image was carried inside
``ToolResultBlock.content`` -- possibly nested further inside TLDR or document
payloads -- the conversion never saw it and the base64 payload stayed in the
serialized result.

These tests pin the full contract:

* PUBLIC and PRIVATE (``INTERNAL``) resolve mixed text + nested images with
  the same traversal, producing presigned URLs or private ``s3://`` URIs.
* Tool call ids, block/text order and ``is_error`` semantics survive.
* Already URI-resolved media is never uploaded again (including on re-runs).
* One block's upload failure is isolated: the other results are still
  serialized with resolved references and no payload is logged/leaked.
* BINARY mode is a complete no-op, including byte-for-byte serialization.
"""

import base64
import io
import json
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from private_gpt.chat.input_models import BlobVisibilityMode
from private_gpt.components.tools import binary_block_decorators as bbd
from private_gpt.components.tools.binary_block_decorators import (
    auto_resolve_media_blocks,
    resolve_media_tree,
)
from private_gpt.events.models import (
    AudioBlock,
    BinaryBlock,
    DocumentBlock,
    ImageBlock,
    TextBlock,
    TLDRBlock,
    ToolResultBlock,
)


class FakeStorage:
    """In-memory stand-in for S3Helper with controllable responses/failures."""

    def __init__(self, *, fail_marker: bytes | None = None) -> None:
        self.uploads: list[dict[str, Any]] = []
        self.presigns: list[str] = []
        self._fail_marker = fail_marker

    def upload_file_to_s3(
        self,
        *,
        filename: str,
        bytes_data: bytes,
        bucket_name: str,
        object_name: str | None = None,
        mime_type: str | None = None,
    ) -> str:
        self.uploads.append(
            {
                "filename": filename,
                "bytes": bytes_data,
                "bucket_name": bucket_name,
                "object_name": object_name,
                "mime_type": mime_type,
            }
        )
        if self._fail_marker is not None and self._fail_marker in bytes_data:
            raise RuntimeError(f"simulated storage failure for {object_name}")
        return f"s3://{bucket_name}/{object_name}"

    def generate_presigned_download_url(self, uri: str, expiration: int = 3600) -> str:
        self.presigns.append(uri)
        return f"https://public.example.com/{uri.removeprefix('s3://')}?sig=fake"


def _png_b64(color: tuple[int, int, int] = (255, 0, 0)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _image(color: tuple[int, int, int] = (255, 0, 0)) -> ImageBlock:
    return ImageBlock.from_base64(_png_b64(color), "image/png")


def _serialize(blocks: list[Any]) -> str:
    return json.dumps([block.model_dump(mode="json") for block in blocks])


def _dumped_content(result: ToolResultBlock) -> list[dict[str, Any]]:
    return result.model_dump(mode="json")["content"]


def _mixed_tool_result(
    *,
    tool_use_id: str = "call_mixed_1",
    is_error: bool = False,
    failing: bool = False,
) -> tuple[ToolResultBlock, dict[str, Any]]:
    """Build a tool result with mixed text and images at several nesting levels."""
    top_image = _image((255, 0, 0))
    tldr_image = _image((0, 255, 0))
    doc_image = _image((0, 0, 255))
    audio = AudioBlock.from_audio(b"ID3fake-audio-bytes", "audio/mpeg")
    already_url = ImageBlock.from_url("https://cdn.example.com/already-resolved.png")
    csv_block = BinaryBlock.from_text("a,b\n1,2\n", "text/csv", filename="result.csv")

    bad_data: str | None = None
    bad_image: ImageBlock | None = None
    if failing:
        bad_data = base64.b64encode(b"FAIL_MARKER_BYTES_SECRET").decode()
        bad_image = ImageBlock.from_base64(bad_data, "image/png")

    tldr = TLDRBlock(
        content=[TextBlock(text="nested summary text"), tldr_image],
    )
    document = DocumentBlock(
        source=DocumentBlock.ContentSource(
            type="content",
            content=[TextBlock(text="document caption"), doc_image],
        )
    )

    content: list[Any] = [
        TextBlock(text="before the top image"),
        top_image,
        TextBlock(text="between images"),
        already_url,
        csv_block,
        audio,
        tldr,
        document,
    ]
    if bad_image is not None:
        content.append(bad_image)
    content.append(TextBlock(text="tail text"))

    result = ToolResultBlock(
        tool_use_id=tool_use_id,
        content=content,
        is_error=is_error,
    )
    refs = {
        "top_image": top_image,
        "tldr_image": tldr_image,
        "doc_image": doc_image,
        "audio": audio,
        "already_url": already_url,
        "csv_block": csv_block,
        "bad_image": bad_image,
        "bad_data": bad_data,
    }
    return result, refs


@pytest.mark.asyncio
async def test_public_mode_resolves_every_nested_media_and_serializes() -> None:
    storage = FakeStorage()
    result, refs = _mixed_tool_result()
    error_image = _image((1, 2, 3))
    error_result = ToolResultBlock(
        tool_use_id="call_error_2",
        is_error=True,
        content=[TextBlock(text="tool blew up"), error_image],
    )

    # Capture original base64 payloads before the in-place rewrite.
    original_payloads = {
        key: refs[key].source.data
        for key in ("top_image", "tldr_image", "doc_image", "audio", "csv_block")
    }
    original_error_image = error_image.source.data

    errors = await resolve_media_tree(
        [result, error_result],
        blob_visibility=BlobVisibilityMode.PUBLIC,
        s3_helper=storage,
        bucket_name="tmp-bucket",
    )

    assert errors == []
    # Six base64 media blocks need upload: top/tldr/doc images, audio, csv,
    # and the error result's image. The pre-resolved CDN image is skipped.
    assert len(storage.uploads) == 6
    assert len(storage.presigns) == 6
    assert {u["bucket_name"] for u in storage.uploads} == {"tmp-bucket"}
    assert {u["mime_type"] for u in storage.uploads} >= {
        "image/png",
        "audio/mpeg",
        "text/csv",
    }
    # The already-resolved URI must not trigger any storage call.
    assert all(
        "already-resolved" not in (u["object_name"] or "") for u in storage.uploads
    )
    assert all("already-resolved" not in uri for uri in storage.presigns)

    wire = _serialize([result, error_result])

    # Tool call ids and error semantics survive serialization.
    dumped_results = [
        result.model_dump(mode="json"),
        error_result.model_dump(mode="json"),
    ]
    assert dumped_results[0]["tool_use_id"] == "call_mixed_1"
    assert dumped_results[0]["type"] == "tool_result"
    assert dumped_results[0]["is_error"] is False
    assert dumped_results[1]["tool_use_id"] == "call_error_2"
    assert dumped_results[1]["is_error"] is True

    # Text/block order is preserved at the top level of the tool result.
    top_types = [block["type"] for block in _dumped_content(result)]
    assert top_types == [
        "text",
        "image",
        "text",
        "image",  # pre-resolved CDN URL
        "binary",
        "audio",
        "tldr",
        "document",
        "text",
    ]
    assert _dumped_content(result)[0]["text"] == "before the top image"
    assert _dumped_content(result)[2]["text"] == "between images"
    assert _dumped_content(result)[-1]["text"] == "tail text"

    # Every uploaded media source is now a public URL.
    for key in ("top_image", "tldr_image", "doc_image", "audio", "csv_block"):
        block = refs[key]
        assert block.source.type == "url"
        assert block.source.url.startswith("https://public.example.com/")
        # The exact original base64 payload must not survive in the wire.
        assert original_payloads[key] not in wire

    assert (
        refs["already_url"].source.url == "https://cdn.example.com/already-resolved.png"
    )
    assert refs["csv_block"].filename == "result.csv"

    # Nested images inside TLDR and Document payloads were rewritten too.
    tldr_dump = result.content[6].model_dump(mode="json")
    assert tldr_dump["content"][1]["source"]["type"] == "url"
    assert tldr_dump["content"][1]["source"]["url"].startswith(
        "https://public.example.com/"
    )
    doc_dump = result.content[7].model_dump(mode="json")
    doc_image_dump = doc_dump["source"]["content"][1]
    assert doc_image_dump["source"]["type"] == "url"
    assert doc_image_dump["source"]["url"].startswith("https://public.example.com/")

    # The error result's image was resolved as well, while is_error stays true.
    assert error_image.source.type == "url"
    assert error_image.source.url.startswith("https://public.example.com/")
    assert original_error_image not in wire

    # No base64 source objects remain anywhere in the serialized tree.
    base64_sources = [
        node
        for node in _iter_dicts(dumped_results)
        if node.get("type") == "base64" and "data" in node
    ]
    assert base64_sources == []


@pytest.mark.asyncio
async def test_private_mode_returns_internal_uris_without_public_urls() -> None:
    storage = FakeStorage()
    result, refs = _mixed_tool_result(tool_use_id="call_private_1")

    errors = await resolve_media_tree(
        result,
        blob_visibility=BlobVisibilityMode.INTERNAL,
        s3_helper=storage,
        bucket_name="private-bucket",
    )

    assert errors == []
    # The mixed fixture carries five base64 media blocks (the CDN image is
    # already URI-backed and is skipped).
    assert len(storage.uploads) == 5
    # PRIVATE must never mint a presigned/public URL.
    assert storage.presigns == []

    for key in ("top_image", "tldr_image", "doc_image", "audio", "csv_block"):
        url = refs[key].source.url
        assert url.startswith("s3://private-bucket/")
        assert "https://" not in url

    wire = _serialize([result])
    assert "https://public.example.com" not in wire
    assert "s3://private-bucket/" in wire

    # The PRIVATE name is an alias of INTERNAL for callers using the task's
    # PUBLIC/PRIVATE vocabulary.
    assert BlobVisibilityMode.PRIVATE is BlobVisibilityMode.INTERNAL
    private_storage = FakeStorage()
    private_result = ToolResultBlock(
        tool_use_id="call_private_alias",
        content=[_image((7, 7, 7))],
    )
    await resolve_media_tree(
        private_result,
        blob_visibility=BlobVisibilityMode.PRIVATE,
        s3_helper=private_storage,
        bucket_name="private-bucket",
    )
    assert private_result.content[0].source.url.startswith("s3://private-bucket/")
    assert private_storage.presigns == []


@pytest.mark.asyncio
async def test_resolved_uris_are_not_reuploaded_on_repeated_runs() -> None:
    storage = FakeStorage()
    base64_image = _image((10, 20, 30))
    uri_binary = BinaryBlock(
        filename="existing.bin",
        source=bbd.URIBinarySource(
            type="url", url="s3://existing-bucket/already-there.bin"
        ),
    )
    url_image = ImageBlock.from_url("https://cdn.example.com/keep.png")
    result = ToolResultBlock(
        tool_use_id="call_idem",
        content=[TextBlock(text="x"), base64_image, uri_binary, url_image],
    )

    await resolve_media_tree(
        result,
        blob_visibility=BlobVisibilityMode.PUBLIC,
        s3_helper=storage,
        bucket_name="b",
    )
    assert len(storage.uploads) == 1
    assert len(storage.presigns) == 1
    first_url = base64_image.source.url

    # Second pass: every source is URI-backed now; nothing is uploaded.
    errors = await resolve_media_tree(
        result,
        blob_visibility=BlobVisibilityMode.PUBLIC,
        s3_helper=storage,
        bucket_name="b",
    )
    assert errors == []
    assert len(storage.uploads) == 1
    assert len(storage.presigns) == 1
    assert base64_image.source.url == first_url
    assert uri_binary.source.url == "s3://existing-bucket/already-there.bin"
    assert url_image.source.url == "https://cdn.example.com/keep.png"


@pytest.mark.asyncio
async def test_one_failed_upload_is_isolated_and_keeps_private_data_safe(
    caplog: pytest.LogCaptureFixture,
) -> None:
    storage = FakeStorage(fail_marker=b"FAIL_MARKER_BYTES_SECRET")
    result, refs = _mixed_tool_result(tool_use_id="call_fail_1", failing=True)
    good_after = _image((9, 9, 9))
    result.content.append(good_after)

    with caplog.at_level(
        "WARNING", logger="private_gpt.components.tools.binary_block_decorators"
    ):
        errors = await resolve_media_tree(
            result,
            blob_visibility=BlobVisibilityMode.INTERNAL,
            s3_helper=storage,
            bucket_name="private-bucket",
        )

    # Exactly the one failing block errored; the walk completed.
    assert len(errors) == 1
    assert "simulated storage failure" in str(errors[0])

    bad = refs["bad_image"]
    assert bad is not None
    # Failed block keeps its original base64 source and never gets a URI.
    assert bad.source.type == "base64"
    assert bad.source.data == refs["bad_data"]
    assert bad.source.model_dump().get("url") is None

    # Neighbouring blocks were still resolved with private references.
    assert refs["top_image"].source.type == "url"
    assert refs["top_image"].source.url.startswith("s3://private-bucket/")
    assert good_after.source.type == "url"
    assert good_after.source.url.startswith("s3://private-bucket/")
    assert refs["tldr_image"].source.type == "url"

    # PRIVATE mode never signs public URLs, even amid a failure.
    assert storage.presigns == []

    # The payload (base64 text or decoded marker) must not be logged.
    assert refs["bad_data"] not in caplog.text
    assert "FAIL_MARKER_BYTES_SECRET" not in caplog.text
    assert "leaving its original payload in place" in caplog.text

    # The serialized result still carries the failed block's original data and
    # the tool result identity/error flag are untouched.
    wire = _serialize([result])
    assert refs["bad_data"] in wire
    dumped = result.model_dump(mode="json")
    assert dumped["tool_use_id"] == "call_fail_1"
    assert dumped["is_error"] is False


@pytest.mark.asyncio
async def test_raise_on_error_propagates_after_all_blocks_are_attempted() -> None:
    storage = FakeStorage(fail_marker=b"FAIL_MARKER")
    before = _image((1, 1, 1))
    bad = ImageBlock.from_base64(base64.b64encode(b"FAIL_MARKER").decode(), "image/png")
    after = _image((2, 2, 2))
    result = ToolResultBlock(
        tool_use_id="call_raise",
        content=[before, bad, after],
    )

    with pytest.raises(RuntimeError, match="simulated storage failure"):
        await resolve_media_tree(
            result,
            blob_visibility=BlobVisibilityMode.PUBLIC,
            s3_helper=storage,
            bucket_name="b",
            raise_on_error=True,
        )

    # All three uploads were attempted before the error surfaced, and the
    # successful neighbours were rewritten.
    assert len(storage.uploads) == 3
    assert before.source.type == "url"
    assert after.source.type == "url"
    assert bad.source.type == "base64"


@pytest.mark.asyncio
async def test_binary_mode_leaves_serialized_result_untouched() -> None:
    storage = FakeStorage()
    result, refs = _mixed_tool_result(tool_use_id="call_binary")
    before_wire = _serialize([result])

    errors = await resolve_media_tree(
        result,
        blob_visibility=BlobVisibilityMode.BINARY,
        s3_helper=storage,
        bucket_name="b",
    )

    assert errors == []
    assert storage.uploads == []
    assert storage.presigns == []
    assert _serialize([result]) == before_wire
    # No source object changed type.
    assert refs["top_image"].source.type == "base64"
    assert refs["csv_block"].source.type == "base64"


@pytest.mark.asyncio
async def test_decorator_resolves_nested_tool_result_tree_end_to_end() -> None:
    storage = FakeStorage()
    result, _ = _mixed_tool_result(tool_use_id="call_decorated")

    @auto_resolve_media_blocks(
        blob_visibility=BlobVisibilityMode.PUBLIC,
        s3_helper=storage,
    )
    async def fake_tool() -> list[Any]:
        return [result]

    returned = await fake_tool()

    assert returned == [result]  # same list/objects, mutated in place
    wire = _serialize(returned)
    assert "call_decorated" in wire
    # Five base64 media blocks in the mixed fixture; the CDN image is skipped.
    assert len(storage.uploads) == 5
    dumped = returned[0].model_dump(mode="json")
    assert dumped["tool_use_id"] == "call_decorated"
    # Mixed text order survives the decorator round-trip.
    assert [b["type"] for b in dumped["content"]][:3] == ["text", "image", "text"]


@pytest.mark.asyncio
async def test_decorator_binary_is_passthrough_and_default_swallows_failures() -> None:
    # BINARY (the decorator default mode) never touches storage.
    binary_result = ToolResultBlock(
        tool_use_id="call_default_binary",
        content=[_image((3, 3, 3))],
    )

    @auto_resolve_media_blocks()
    async def binary_tool() -> list[Any]:
        return [binary_result]

    assert await binary_tool() == [binary_result]
    assert binary_result.content[0].source.type == "base64"

    # Default raise_on_error=False: a storage failure must not escape the
    # decorated tool and the original result list is returned.
    failing_storage = FakeStorage(fail_marker=b"FAIL")
    failing_result = ToolResultBlock(
        tool_use_id="call_decorated_fail",
        content=[
            _image((4, 4, 4)),
            ImageBlock.from_base64(base64.b64encode(b"FAIL").decode(), "image/png"),
        ],
    )

    @auto_resolve_media_blocks(
        blob_visibility=BlobVisibilityMode.PUBLIC,
        s3_helper=failing_storage,
    )
    async def failing_tool() -> list[Any]:
        return [failing_result]

    returned = await failing_tool()
    assert returned == [failing_result]
    # The good block was still resolved despite the sibling failure.
    assert failing_result.content[0].source.type == "url"
    assert failing_result.content[1].source.type == "base64"

    # Opt-in propagation preserves the decorator's original error semantics.
    @auto_resolve_media_blocks(
        blob_visibility=BlobVisibilityMode.PUBLIC,
        s3_helper=failing_storage,
        raise_on_error=True,
    )
    async def strict_tool() -> list[Any]:
        return [failing_result]

    with pytest.raises(RuntimeError, match="simulated storage failure"):
        await strict_tool()


@pytest.mark.asyncio
async def test_resolver_falls_back_to_global_injector_and_settings(
    monkeypatch: Any,
) -> None:
    storage = FakeStorage()
    monkeypatch.setattr(
        bbd,
        "get_global_injector",
        lambda: SimpleNamespace(get=lambda _interface: storage),
    )
    monkeypatch.setattr(
        bbd,
        "settings",
        lambda: SimpleNamespace(
            s3=SimpleNamespace(temporary_bucket_name="settings-bucket")
        ),
    )

    result = ToolResultBlock(
        tool_use_id="call_injector",
        content=[_image((5, 5, 5))],
    )
    errors = await resolve_media_tree(
        result,
        blob_visibility=BlobVisibilityMode.INTERNAL,
    )

    assert errors == []
    assert len(storage.uploads) == 1
    assert storage.uploads[0]["bucket_name"] == "settings-bucket"
    assert result.content[0].source.url.startswith("s3://settings-bucket/")


@pytest.mark.asyncio
async def test_legacy_single_block_helper_still_works() -> None:
    storage = FakeStorage()
    block = BinaryBlock.from_text("hello", "text/plain", filename="note.txt")

    await bbd._transform_media_block_inplace(
        block,
        BlobVisibilityMode.PUBLIC,
        s3_helper=storage,
        bucket_name="b",
    )
    assert block.source.type == "url"
    assert block.source.url.startswith("https://public.example.com/")

    failing = BinaryBlock.from_bytes(b"FAIL", "text/plain", filename="bad.txt")
    # Default (raise_on_error=False) logs and skips.
    await bbd._transform_media_block_inplace(
        failing,
        BlobVisibilityMode.PUBLIC,
        raise_on_error=False,
        s3_helper=FakeStorage(fail_marker=b"FAIL"),
        bucket_name="b",
    )
    assert failing.source.type == "base64"

    with pytest.raises(RuntimeError, match="simulated storage failure"):
        await bbd._transform_media_block_inplace(
            failing,
            BlobVisibilityMode.PUBLIC,
            raise_on_error=True,
            s3_helper=FakeStorage(fail_marker=b"FAIL"),
            bucket_name="b",
        )


def _iter_dicts(node: Any) -> list[dict[str, Any]]:
    """Yield every dict nested inside a serialized structure."""
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        found.append(node)
        for value in node.values():
            found.extend(_iter_dicts(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_iter_dicts(item))
    return found
