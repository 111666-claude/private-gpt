"""Tests for the ingestion content/processing fingerprint cache.

Covers both ingestion paths (synchronous local scheduler and asynchronous
Celery tasks) and the four guarantees of the fingerprint mechanism:

1. Re-ingesting an unchanged artifact with unchanged processing settings is
   served from the cache: no parsing, no embedding, no vector-store write.
2. Changing the content (different bytes) forces a full rebuild.
3. Changing the processing configuration (chunking/model settings) forces a
   full rebuild even when the content is byte-identical.
4. Concurrent same-version requests produce a single effective write, and a
   failed attempt never leaves a fingerprint that could be served as a fake
   cache success.

Embedding usage is measured by wrapping the mock embedding model's batch
methods, and vector-store usage by wrapping Qdrant's ``add``/``async_add``.
"""

import base64
import threading
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from private_gpt.components.embedding.embedding_component import EmbeddingComponent
from private_gpt.components.ingest.ingest_component import IngestComponent
from private_gpt.components.ingest.ingestion_fingerprint import (
    build_ingestion_fingerprint,
    build_processing_fingerprint,
)
from private_gpt.components.ingest.metadata_helper import MetadataKeys
from private_gpt.components.ingest.utils import get_file_info
from private_gpt.components.vector_store.patched_qdrant_store import (
    PatchedQdrantVectorStore,
)
from private_gpt.di import set_global_injector
from private_gpt.server.ingest.ingest_router import (
    IngestAsyncBody,
    IngestBody,
    IngestResponse,
)
from private_gpt.server.ingest.ingest_service import IngestService
from private_gpt.server.utils.artifact_input import FileArtifact
from tests.fixtures.ingest_helper import IngestHelper
from tests.fixtures.mock_injector import MockInjector

FIXTURE_DIR = Path(__file__).parents[0]


class EmbeddingCallCounter:
    """Wraps the active embedding model and counts embedding batch calls.

    Both the synchronous (``get_text_embedding_batch``) and asynchronous
    (``aget_text_embedding_batch``) entry points used by ``ExtendIndex`` are
    instrumented, so the counter is independent of the ``use_async`` setting.

    ``MockEmbedding`` is a pydantic model, so its instances reject attribute
    assignment; the wrappers are therefore installed on the model's class and
    restored on exit, which also covers every component resolving the model
    through the embedding registry.
    """

    def __init__(self, embedding_component: EmbeddingComponent) -> None:
        self._component = embedding_component
        self.embed_calls = 0
        self.embedded_texts = 0
        self._model_class: type | None = None
        self._patched: list[Any] = []

    def __enter__(self) -> "EmbeddingCallCounter":
        from llama_index.core.base.embeddings.base import BaseEmbedding

        model = self._component.get_embed()
        # Capture bound originals BEFORE patching the class: the
        # instrumentation dispatcher wraps the unbound functions, so calling
        # them manually with explicit self breaks signature binding.
        bound_sync = BaseEmbedding.get_text_embedding_batch.__get__(model)
        bound_async = BaseEmbedding.aget_text_embedding_batch.__get__(model)
        counter = self

        def counting_sync(
            inner_self: Any, texts: list[str], *args: Any, **kwargs: Any
        ) -> list:
            del inner_self
            counter.embed_calls += 1
            counter.embedded_texts += len(texts)
            return bound_sync(texts, *args, **kwargs)

        async def counting_async(
            inner_self: Any, texts: list[str], *args: Any, **kwargs: Any
        ) -> list:
            del inner_self
            counter.embed_calls += 1
            counter.embedded_texts += len(texts)
            return await bound_async(texts, *args, **kwargs)

        self._patched = [
            patch.object(BaseEmbedding, "get_text_embedding_batch", counting_sync),
            patch.object(BaseEmbedding, "aget_text_embedding_batch", counting_async),
        ]
        for patcher in self._patched:
            patcher.start()
        return self

    def __exit__(self, *exc: object) -> None:
        for patcher in self._patched:
            patcher.stop()


class VectorWriteCounter:
    """Counts unique node writes reaching the Qdrant vector store.

    Nodes are tracked by id rather than by ``add`` invocations: ingestion
    splits a document into batches, and the local Qdrant ``async_add``
    delegates back to ``add`` in a worker thread, so call counts alone would
    over-count a single logical write.
    """

    def __init__(self) -> None:
        self.add_calls = 0
        self.written_node_ids: set[str] = set()
        self._patched: list[Any] = []

    @property
    def added_nodes(self) -> int:
        return len(self.written_node_ids)

    def _record(self, nodes: list) -> None:
        self.add_calls += 1
        for node in nodes:
            self.written_node_ids.add(node.node_id)

    def __enter__(self) -> "VectorWriteCounter":
        original_add = PatchedQdrantVectorStore.add
        original_async_add = PatchedQdrantVectorStore.async_add

        def counting_add(store: Any, nodes: list, **kwargs: Any) -> list[str]:
            self._record(nodes)
            return original_add(store, nodes, **kwargs)

        async def counting_async_add(store: Any, nodes: list, **kwargs: Any) -> list:
            self._record(nodes)
            return await original_async_add(store, nodes, **kwargs)

        self._patched = [
            patch.object(PatchedQdrantVectorStore, "add", counting_add),
            patch.object(PatchedQdrantVectorStore, "async_add", counting_async_add),
        ]
        for patcher in self._patched:
            patcher.start()
        return self

    def __exit__(self, *exc: object) -> None:
        for patcher in self._patched:
            patcher.stop()


def _ingest_body(path: Path, collection: str, artifact: str) -> IngestBody:
    base64_content = base64.b64encode(path.read_bytes()).decode("utf-8")
    return IngestBody(
        input=FileArtifact(value=base64_content),
        artifact=artifact,
        collection=collection,
        metadata={"file_name": path.name},
    )


def _write_tmp_txt(content: str) -> Path:
    path = FIXTURE_DIR / f"fingerprint_input_{uuid.uuid4().hex}.txt"
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Fingerprint unit tests (fixed document, no services required)
# ---------------------------------------------------------------------------


def test_fingerprint_stable_for_same_content_and_config() -> None:
    config = {"chunk_size": 100, "reader_mode": "auto", "embedding_model": "mock"}
    first = build_ingestion_fingerprint("content-hash-abc", config)
    second = build_ingestion_fingerprint("content-hash-abc", dict(config))
    assert first is not None
    assert first == second


def test_fingerprint_changes_with_content() -> None:
    config = {"chunk_size": 100}
    first = build_ingestion_fingerprint("hash-one", config)
    second = build_ingestion_fingerprint("hash-two", config)
    assert first != second


def test_fingerprint_changes_with_processing_config() -> None:
    base = {"chunk_size": 100, "chunk_overlap": 0}
    changed = {"chunk_size": 200, "chunk_overlap": 0}
    first = build_processing_fingerprint(base)
    second = build_processing_fingerprint(changed)
    assert first != second

    # Key ordering must not affect the fingerprint.
    reordered = {"chunk_overlap": 0, "chunk_size": 100}
    assert build_processing_fingerprint(base) == build_processing_fingerprint(reordered)


def test_fingerprint_none_without_content_hash() -> None:
    assert build_ingestion_fingerprint(None, {"chunk_size": 100}) is None


# ---------------------------------------------------------------------------
# Synchronous ingestion (local scheduler, real Qdrant + mock embeddings)
# ---------------------------------------------------------------------------


def test_sync_reingest_unchanged_artifact_uses_cache(
    test_client: TestClient,
    injector: MockInjector,
    ingest_helper: IngestHelper,
) -> None:
    collection = str(uuid.uuid4())
    artifact = "cached_doc"
    path = FIXTURE_DIR / "test.txt"
    embedding_component = injector.get(EmbeddingComponent)

    with (
        EmbeddingCallCounter(embedding_component) as first_counter,
        VectorWriteCounter() as first_writes,
    ):
        result = ingest_helper.ingest_file(
            path, collection=collection, artifact=artifact
        )
    assert len(result.data) == 1
    assert first_counter.embed_calls > 0
    assert first_writes.add_calls > 0
    embedded_on_first_ingest = first_counter.embedded_texts

    # Second ingestion of the exact same version: everything must be cached.
    with (
        EmbeddingCallCounter(embedding_component) as second_counter,
        VectorWriteCounter() as second_writes,
    ):
        result = ingest_helper.ingest_file(
            path, collection=collection, artifact=artifact
        )
    assert len(result.data) == 1
    assert result.data[0].artifact == artifact
    assert second_counter.embed_calls == 0
    assert second_counter.embedded_texts == 0
    assert second_writes.add_calls == 0
    assert second_writes.added_nodes == 0

    # The stored nodes carry the combined fingerprint.
    service = injector.get(IngestService)
    nodes = service.node_store_component.filtered_nodes(
        collection=collection, artifacts=[artifact], limit=1
    )
    assert nodes
    assert MetadataKeys.INGESTION_FINGERPRINT.value in nodes[0].metadata

    ingest_helper.delete_file(collection, artifact)
    assert embedded_on_first_ingest > 0


def test_sync_changed_content_forces_rebuild(
    test_client: TestClient,
    injector: MockInjector,
    ingest_helper: IngestHelper,
) -> None:
    collection = str(uuid.uuid4())
    artifact = "changing_doc"
    first_path = _write_tmp_txt("First version of the fixed document content.")
    second_path = _write_tmp_txt("Second version with different bytes entirely.")
    embedding_component = injector.get(EmbeddingComponent)

    try:
        with EmbeddingCallCounter(embedding_component) as first_counter:
            ingest_helper.ingest_file(
                first_path, collection=collection, artifact=artifact
            )
        assert first_counter.embed_calls > 0

        with (
            EmbeddingCallCounter(embedding_component) as second_counter,
            VectorWriteCounter() as writes,
        ):
            ingest_helper.ingest_file(
                second_path, collection=collection, artifact=artifact
            )
        # Different content => no cache hit: parsing, embedding and writing run.
        assert second_counter.embed_calls > 0
        assert writes.added_nodes > 0

        # A third, unchanged call is cached again.
        with EmbeddingCallCounter(embedding_component) as third_counter:
            result = ingest_helper.ingest_file(
                second_path, collection=collection, artifact=artifact
            )
        assert len(result.data) == 1
        assert third_counter.embed_calls == 0
    finally:
        first_path.unlink(missing_ok=True)
        second_path.unlink(missing_ok=True)
        ingest_helper.delete_file(collection, artifact)


def test_sync_changed_processing_config_forces_rebuild(
    test_client: TestClient,
    injector: MockInjector,
    ingest_helper: IngestHelper,
) -> None:
    collection = str(uuid.uuid4())
    artifact = "config_doc"
    path = _write_tmp_txt("Fixed document used to test config-driven rebuilds.")
    embedding_component = injector.get(EmbeddingComponent)

    try:
        with EmbeddingCallCounter(embedding_component) as first_counter:
            ingest_helper.ingest_file(path, collection=collection, artifact=artifact)
        assert first_counter.embed_calls > 0

        # Same bytes, but a changed processing configuration: the processing
        # fingerprint changes and the artifact must be fully rebuilt.
        ingest_component = injector.get(IngestComponent)
        original_config = ingest_component.processing_config()
        mutated_config = {
            **original_config,
            "chunk_size": original_config["chunk_size"] + 1,
        }
        with (
            patch.object(
                ingest_component, "processing_config", return_value=mutated_config
            ),
            EmbeddingCallCounter(embedding_component) as second_counter,
            VectorWriteCounter() as writes,
        ):
            result = ingest_helper.ingest_file(
                path, collection=collection, artifact=artifact
            )
        assert len(result.data) == 1
        assert second_counter.embed_calls > 0
        assert writes.added_nodes > 0

        # With the original configuration restored, nothing matches the new
        # fingerprint either; the original version must likewise rebuild.
        with EmbeddingCallCounter(embedding_component) as third_counter:
            ingest_helper.ingest_file(path, collection=collection, artifact=artifact)
        assert third_counter.embed_calls > 0
    finally:
        path.unlink(missing_ok=True)
        ingest_helper.delete_file(collection, artifact)


def test_sync_concurrent_same_version_single_effective_write(
    test_client: TestClient,
    injector: MockInjector,
    ingest_helper: IngestHelper,
) -> None:
    collection = str(uuid.uuid4())
    artifact = "concurrent_doc"
    path = FIXTURE_DIR / "test.txt"

    from private_gpt.server.ingest.ingest_service import IngestService

    # Establish how many nodes a single ingestion of this document writes.
    service = injector.get(IngestService)
    baseline = ingest_helper.ingest_file(
        path, collection=collection, artifact="concurrent_baseline"
    )
    assert len(baseline.data) == 1
    baseline_node_ids = {
        node.node_id
        for node in service.node_store_component.filtered_nodes(
            collection=collection, artifacts=["concurrent_baseline"]
        )
    }
    assert baseline_node_ids

    barrier = threading.Barrier(2)
    results: list[IngestResponse] = []
    errors: list[Exception] = []

    original_populate = IngestService.populate_vector_index

    def barrier_populate(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Release both requests together *before* the artifact lock is taken,
        # proving the lock (not scheduling luck) serializes the writes.
        barrier.wait(timeout=30)
        return original_populate(self, *args, **kwargs)

    def worker() -> None:
        try:
            results.append(
                ingest_helper.ingest_file(
                    path, collection=collection, artifact=artifact
                )
            )
        except Exception as exc:
            errors.append(exc)

    with (
        patch(
            "private_gpt.server.ingest.ingest_service.IngestService.populate_vector_index",
            barrier_populate,
        ),
        VectorWriteCounter() as writes,
    ):
        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)

    assert not errors
    assert len(results) == 2
    assert all(len(r.data) == 1 for r in results)
    # Two concurrent requests produced exactly one document's worth of nodes:
    # the second request was served from the first one's committed cache.
    assert writes.added_nodes == len(baseline_node_ids)
    stored_node_ids = {
        node.node_id
        for node in service.node_store_component.filtered_nodes(
            collection=collection, artifacts=[artifact]
        )
    }
    assert len(stored_node_ids) == len(baseline_node_ids)

    ingest_helper.delete_file(collection, artifact)
    ingest_helper.delete_file(collection, "concurrent_baseline")


def test_sync_failed_ingestion_leaves_no_cache_hit(
    test_client: TestClient,
    injector: MockInjector,
    ingest_helper: IngestHelper,
) -> None:
    collection = str(uuid.uuid4())
    artifact = "failed_doc"
    path = _write_tmp_txt("Document whose first ingestion attempt fails.")
    embedding_component = injector.get(EmbeddingComponent)
    ingest_component = injector.get(IngestComponent)

    try:
        # Make the first embedding attempt fail inside load_index. The
        # fingerprint only exists on in-memory nodes at this point: nothing is
        # committed, so no cache entry may exist afterwards.
        from llama_index.core.base.embeddings.base import BaseEmbedding

        model = embedding_component.get_embed()
        original_batch = BaseEmbedding.get_text_embedding_batch.__get__(model)
        failing = {"active": True}

        def flaky_batch(
            inner_self: Any, texts: list[str], *args: Any, **kwargs: Any
        ) -> list:
            del inner_self
            if failing["active"]:
                raise RuntimeError("simulated embedding outage")
            return original_batch(texts, *args, **kwargs)

        # The embedding outage surfaces through the HTTP layer; the ingest
        # helper asserts on the non-200 response.
        with (
            patch.object(
                BaseEmbedding,
                "get_text_embedding_batch",
                flaky_batch,
            ),
            pytest.raises(AssertionError, match=r"simulated embedding outage|500"),
        ):
            ingest_helper.ingest_file(path, collection=collection, artifact=artifact)

        # No fingerprint-bearing node was committed by the failed attempt.
        file_info = get_file_info(path, file_name=path.name)
        assert (
            ingest_component.get_cached_ingestion(
                artifact=artifact, collection=collection, file_info=file_info
            )
            is None
        )

        # Retry after the failure is repaired: it must run a full ingestion
        # instead of returning a fake cached success.
        failing["active"] = False
        with (
            EmbeddingCallCounter(embedding_component) as retry_counter,
            VectorWriteCounter() as writes,
        ):
            result = ingest_helper.ingest_file(
                path, collection=collection, artifact=artifact
            )
        assert len(result.data) == 1
        assert retry_counter.embed_calls > 0
        assert writes.added_nodes > 0

        # Now the retry's committed fingerprint makes the next call cached.
        with EmbeddingCallCounter(embedding_component) as cached_counter:
            result = ingest_helper.ingest_file(
                path, collection=collection, artifact=artifact
            )
        assert len(result.data) == 1
        assert cached_counter.embed_calls == 0
    finally:
        path.unlink(missing_ok=True)
        ingest_helper.delete_file(collection, artifact)


# ---------------------------------------------------------------------------
# Asynchronous ingestion (Celery eager tasks)
# ---------------------------------------------------------------------------


def test_async_reingest_unchanged_artifact_uses_cache(
    test_client: TestClient,
    injector: MockInjector,
    ingest_helper: IngestHelper,
) -> None:
    from unittest.mock import Mock

    from private_gpt.components.broker.broker_component import BrokerComponent
    from private_gpt.components.ingestion.ingestion_scheduler import (
        IngestionSchedulerFactory,
    )
    from private_gpt.components.storage.s3_helper import S3Helper

    collection = str(uuid.uuid4())
    artifact = "async_cached_doc"
    path = FIXTURE_DIR / "test.txt"

    settings = injector.bind_settings({"scheduler": {"ingestion": {"mode": "celery"}}})
    factory = IngestionSchedulerFactory(
        settings=settings,
        injector=injector.test_injector,
    )
    injector.bind_mock(IngestionSchedulerFactory, factory)
    injector.bind_mock(BrokerComponent, Mock(BrokerComponent))
    injector.bind_mock(S3Helper, Mock(S3Helper))
    set_global_injector(injector.test_injector)

    embedding_component = injector.get(EmbeddingComponent)
    # The Celery path uploads FileArtifact inputs through S3; the mocked S3
    # helper cannot really upload, so use a local-path URI just like the
    # existing async route tests. The fingerprint logic is input-agnostic.
    from private_gpt.server.utils.artifact_input import UriArtifact

    ingest_body = IngestBody(
        input=UriArtifact(value=str(path)),
        artifact=artifact,
        collection=collection,
        metadata={"file_name": path.name},
    )
    body = IngestAsyncBody(ingest_body=ingest_body)

    try:
        with (
            patch(
                "private_gpt.celery.base.create_application_injector",
                return_value=injector.test_injector,
            ),
            EmbeddingCallCounter(embedding_component) as first_counter,
        ):
            response = test_client.post(
                "/v1/artifacts/ingest/async", json=body.model_dump()
            )
        assert response.status_code == 200
        parse_task_id = response.json()["task_id"]

        status = test_client.get(f"/v1/artifacts/ingest/async/{parse_task_id}").json()
        store_task_id = status["task_result"]
        store_status = test_client.get(
            f"/v1/artifacts/ingest/async/{store_task_id}"
        ).json()
        assert store_status["task_status"] == "SUCCESS"
        assert first_counter.embed_calls > 0

        # Second identical async request: parse and store tasks run but neither
        # parses, embeds nor writes — the cache short-circuits both.
        with (
            patch(
                "private_gpt.celery.base.create_application_injector",
                return_value=injector.test_injector,
            ),
            EmbeddingCallCounter(embedding_component) as second_counter,
            VectorWriteCounter() as second_writes,
        ):
            response = test_client.post(
                "/v1/artifacts/ingest/async", json=body.model_dump()
            )
            parse_task_id = response.json()["task_id"]
            status = test_client.get(
                f"/v1/artifacts/ingest/async/{parse_task_id}"
            ).json()
            store_task_id = status["task_result"]
            store_status = test_client.get(
                f"/v1/artifacts/ingest/async/{store_task_id}"
            ).json()

        assert store_status["task_status"] == "SUCCESS"
        cached_result = IngestResponse.model_validate(store_status["task_result"])
        assert len(cached_result.data) == 1
        assert cached_result.data[0].artifact == artifact
        assert second_counter.embed_calls == 0
        assert second_writes.add_calls == 0
    finally:
        ingest_helper.delete_file(collection, artifact)
