"""Sync and async ingestion tests for password-protected PDFs.

Covers the requirements from the PDF ingestion task:

* a locally fixed encrypted PDF (``pdf_password_protected.pdf``, AES-256,
  fixed password ``ENCRYPTED_PASSWORD``) is unlocked with the one-time
  password and then parsed / chunked / indexed like a normal PDF, keeping
  its source (``file_name``) citation metadata;
* a wrong password and a missing password fail explicitly with HTTP 400
  (sync) / FAILURE task status (async) and leave no artifact nodes;
* a failure halfway through indexing rolls partial batches back, for both
  the in-process sync path and the eager Celery async pipeline;
* the password never appears in HTTP responses, stored node metadata,
  Celery task results or broker callback payloads;
* non-encrypted PDFs keep working without any password.
"""

import base64
import logging
import uuid
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from private_gpt.components.broker.broker_component import BrokerComponent
from private_gpt.components.ingestion.ingestion_scheduler import (
    IngestionSchedulerFactory,
)
from private_gpt.components.node_store.node_store_component import (
    NodeStoreComponent,
)
from private_gpt.di import set_global_injector
from private_gpt.server.ingest.ingest_router import (
    IngestAsyncBody,
    IngestBody,
    IngestResponse,
)
from private_gpt.server.ingest.ingest_service import IngestService
from private_gpt.server.utils.artifact_input import FileArtifact, UriArtifact
from private_gpt.server.utils.callback import AMQP, Callback
from tests.fixtures.mock_injector import MockInjector

TEST_FOLDER = Path(__file__).parent
ENCRYPTED_PDF = TEST_FOLDER / "pdf_password_protected.pdf"
PLAIN_PDF = TEST_FOLDER / "pdf_with_multiple_pages.pdf"

# Fixed password of the committed encrypted fixture.
ENCRYPTED_PASSWORD = "Pgpt#Encrypt-2026"
WRONG_PASSWORD = "wrong-marker-password-zzz"

_DISTINCTIVE_TEXT = "Pepe"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _new_collection(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def _artifact_nodes(injector: MockInjector, collection: str, artifact: str):
    return injector.get(NodeStoreComponent).filtered_nodes(
        collection=collection, artifacts=[artifact]
    )


def _force_delete(injector: MockInjector, collection: str, artifact: str) -> None:
    try:
        injector.get(IngestService).delete(
            collection=collection, artifact=artifact, force=True
        )
    except Exception:
        logging.getLogger(__name__).warning(
            "Cleanup failed for %s/%s", collection, artifact, exc_info=True
        )


def _published_body_blobs(broker_mock: Mock) -> list[bytes]:
    blobs: list[bytes] = []
    for call in broker_mock.publish.call_args_list:
        body = call.kwargs.get("body")
        if isinstance(body, bytes):
            blobs.append(body)
        elif isinstance(body, str):
            blobs.append(body.encode("utf-8"))
    return blobs


def _configure_celery_scheduler(injector: MockInjector) -> Mock:
    """Switch the request-scoped scheduler factory to the Celery implementation."""
    settings = injector.bind_settings({"scheduler": {"ingestion": {"mode": "celery"}}})
    factory = IngestionSchedulerFactory(
        settings=settings,
        injector=injector.test_injector,
    )
    injector.bind_mock(IngestionSchedulerFactory, factory)
    broker_mock = Mock(BrokerComponent)
    injector.bind_mock(BrokerComponent, broker_mock)
    set_global_injector(injector.test_injector)
    return broker_mock


def _async_body(
    collection: str,
    artifact: str,
    pdf_password: str | None,
) -> IngestAsyncBody:
    return IngestAsyncBody(
        ingest_body=IngestBody(
            artifact=artifact,
            collection=collection,
            input=UriArtifact(value=str(ENCRYPTED_PDF.resolve())),
            metadata={"file_name": ENCRYPTED_PDF.name},
            pdf_password=pdf_password,
        ),
        callback=Callback(
            amqp=AMQP(
                exchange="main",
                routing_key_done="ingest.done",
                routing_key_progress="ingest.progress",
                routing_key_error="ingest.error",
            ),
            properties={"test": "encrypted-pdf"},
        ),
    )


def _poll_task(client: TestClient, task_id: str) -> dict:
    response = client.get(f"/v1/artifacts/ingest/async/{task_id}")
    assert response.status_code == 200, response.text
    return response.json()


# ---------------------------------------------------------------------------
# Synchronous (in-process / local scheduler) behaviour
# ---------------------------------------------------------------------------


def test_sync_encrypted_pdf_correct_password_is_indexed_with_sources(
    test_client: TestClient, injector: MockInjector, caplog: pytest.LogCaptureFixture
) -> None:
    collection = _new_collection("enc-sync-ok")
    artifact = "encrypted-frog-sync"
    caplog.set_level(logging.INFO)

    try:
        response = test_client.post(
            "/v1/artifacts/ingest",
            json={
                "artifact": artifact,
                "collection": collection,
                "input": {"type": "file", "value": _b64(ENCRYPTED_PDF)},
                "metadata": {"file_name": ENCRYPTED_PDF.name},
                "pdf_password": ENCRYPTED_PASSWORD,
            },
        )
        assert response.status_code == 200, response.text
        result = IngestResponse.model_validate(response.json())
        assert len(result.data) == 1
        assert result.data[0].artifact == artifact

        # The password never reaches the HTTP response or logs.
        assert ENCRYPTED_PASSWORD not in response.text
        assert ENCRYPTED_PASSWORD not in caplog.text

        # Source/citation metadata (file name) is preserved on the stored nodes.
        nodes = _artifact_nodes(injector, collection, artifact)
        assert nodes, "Unlocked PDF nodes must be persisted in the node store"
        contents = [node.get_content() for node in nodes]
        assert any(_DISTINCTIVE_TEXT in text for text in contents)
        for node in nodes:
            metadata_blob = repr(node.metadata)
            assert ENCRYPTED_PASSWORD not in metadata_blob
            assert node.metadata.get("file_name") == ENCRYPTED_PDF.name

        # The document is listed through the artifacts API with source metadata.
        listing = test_client.get(f"/v1/artifacts/list?collection={collection}")
        assert listing.status_code == 200
        listing_json = listing.json()
        assert ENCRYPTED_PASSWORD not in listing.text
        listed = [
            doc for doc in listing_json["data"] if doc.get("artifact") == artifact
        ]
        assert len(listed) == 1
        assert listed[0]["doc_metadata"].get("file_name") == ENCRYPTED_PDF.name
    finally:
        _force_delete(injector, collection, artifact)


def test_sync_password_alias_is_accepted(
    test_client: TestClient, injector: MockInjector
) -> None:
    """A generic top-level ``password`` key is accepted as the one-time password."""
    collection = _new_collection("enc-sync-alias")
    artifact = "encrypted-frog-alias"
    try:
        response = test_client.post(
            "/v1/artifacts/ingest",
            json={
                "artifact": artifact,
                "collection": collection,
                "input": {"type": "file", "value": _b64(ENCRYPTED_PDF)},
                "metadata": {"file_name": ENCRYPTED_PDF.name},
                "password": ENCRYPTED_PASSWORD,
            },
        )
        assert response.status_code == 200, response.text
        assert _artifact_nodes(injector, collection, artifact)
    finally:
        _force_delete(injector, collection, artifact)


def test_sync_wrong_password_fails_explicitly_without_partial_index(
    test_client: TestClient, injector: MockInjector, caplog: pytest.LogCaptureFixture
) -> None:
    collection = _new_collection("enc-sync-wrong")
    artifact = "encrypted-frog-wrong"
    caplog.set_level(logging.DEBUG)

    try:
        response = test_client.post(
            "/v1/artifacts/ingest",
            json={
                "artifact": artifact,
                "collection": collection,
                "input": {"type": "file", "value": _b64(ENCRYPTED_PDF)},
                "metadata": {"file_name": ENCRYPTED_PDF.name},
                "pdf_password": WRONG_PASSWORD,
            },
        )
        assert response.status_code == 400, response.text
        body = response.text
        assert "password is incorrect" in body.lower()
        # The supplied secret must not be echoed in the error response or logs.
        assert WRONG_PASSWORD not in body
        assert ENCRYPTED_PASSWORD not in body
        assert WRONG_PASSWORD not in caplog.text

        # No half-built index / nodes for the failed artifact.
        assert _artifact_nodes(injector, collection, artifact) == []
    finally:
        _force_delete(injector, collection, artifact)


def test_sync_missing_password_fails_explicitly(
    test_client: TestClient, injector: MockInjector
) -> None:
    collection = _new_collection("enc-sync-nopw")
    artifact = "encrypted-frog-nopw"
    try:
        response = test_client.post(
            "/v1/artifacts/ingest",
            json={
                "artifact": artifact,
                "collection": collection,
                "input": {"type": "file", "value": _b64(ENCRYPTED_PDF)},
                "metadata": {"file_name": ENCRYPTED_PDF.name},
            },
        )
        assert response.status_code == 400, response.text
        assert "requires a password" in response.text.lower()
        assert _artifact_nodes(injector, collection, artifact) == []
    finally:
        _force_delete(injector, collection, artifact)


def test_sync_unencrypted_pdf_keeps_working_without_password(
    test_client: TestClient, injector: MockInjector
) -> None:
    collection = _new_collection("plain-sync")
    artifact = "plain-frog"
    try:
        response = test_client.post(
            "/v1/artifacts/ingest",
            json={
                "artifact": artifact,
                "collection": collection,
                "input": {"type": "file", "value": _b64(PLAIN_PDF)},
                "metadata": {"file_name": PLAIN_PDF.name},
            },
        )
        assert response.status_code == 200, response.text
        result = IngestResponse.model_validate(response.json())
        assert len(result.data) == 1
        nodes = _artifact_nodes(injector, collection, artifact)
        assert any(_DISTINCTIVE_TEXT in node.get_content() for node in nodes)
    finally:
        _force_delete(injector, collection, artifact)


def test_sync_mid_index_failure_rolls_back_partial_batches(
    injector: MockInjector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after the first embedding/insert batch must remove all nodes."""
    from llama_index.core.indices.vector_store.base import VectorStoreIndex

    collection = _new_collection("enc-sync-midfail")
    artifact = "encrypted-frog-midfail-sync"
    service = injector.get(IngestService)
    # Pre-create the empty artifact index so initialize() inside ingest is a
    # no-op and the patched insert only sees real node batches.
    service.initialize_artifact_indices(collection=collection, artifact=artifact)

    original_insert_nodes = VectorStoreIndex.insert_nodes
    state = {"calls": 0, "first_batch_size": 0}

    def flaky_insert_nodes(self, nodes, **kwargs):
        state["calls"] += 1
        if state["calls"] == 1:
            state["first_batch_size"] = len(nodes)
            return original_insert_nodes(self, nodes, **kwargs)
        raise RuntimeError("simulated sync mid-index failure")

    monkeypatch.setattr(VectorStoreIndex, "insert_nodes", flaky_insert_nodes)

    body = IngestBody(
        artifact=artifact,
        collection=collection,
        input=FileArtifact(value=_b64(ENCRYPTED_PDF)),
        metadata={"file_name": ENCRYPTED_PDF.name},
        pdf_password=ENCRYPTED_PASSWORD,
    )
    scheduler = injector.get(IngestionSchedulerFactory).get()

    try:
        with pytest.raises(RuntimeError, match="simulated sync mid-index failure"):
            scheduler.ingest(body)

        # The first batch really was written (proving the failure was midway),
        # but the rollback removed every node of the artifact.
        assert state["first_batch_size"] > 0
        assert _artifact_nodes(injector, collection, artifact) == []
    finally:
        _force_delete(injector, collection, artifact)


# ---------------------------------------------------------------------------
# Asynchronous (Celery eager parse -> store pipeline) behaviour
# ---------------------------------------------------------------------------


def test_async_encrypted_pdf_correct_password_succeeds_and_keeps_secret_out_of_results(
    test_client: TestClient, injector: MockInjector
) -> None:
    broker_mock = _configure_celery_scheduler(injector)
    collection = _new_collection("enc-async-ok")
    artifact = "encrypted-frog-async"
    body = _async_body(collection, artifact, ENCRYPTED_PASSWORD)

    try:
        with patch(
            "private_gpt.celery.base.create_application_injector",
            return_value=injector.test_injector,
        ):
            post_response = test_client.post(
                "/v1/artifacts/ingest/async", json=body.model_dump()
            )
            assert post_response.status_code == 200, post_response.text
            parse_task_id = post_response.json()["task_id"]

            parse_status = _poll_task(test_client, parse_task_id)
            assert parse_status["task_status"] == "SUCCESS", parse_status
            store_task_id = parse_status["task_result"]
            assert isinstance(store_task_id, str)

            store_status = _poll_task(test_client, store_task_id)
            assert store_status["task_status"] == "SUCCESS", store_status
            ingest_result = IngestResponse.model_validate(store_status["task_result"])
            assert len(ingest_result.data) == 1
            assert ingest_result.data[0].artifact == artifact

            # Task status payloads never contain the password.
            assert ENCRYPTED_PASSWORD not in str(parse_status)
            assert ENCRYPTED_PASSWORD not in str(store_status)

        # Stored nodes are searchable and keep source metadata.
        nodes = _artifact_nodes(injector, collection, artifact)
        assert nodes
        assert any(_DISTINCTIVE_TEXT in node.get_content() for node in nodes)
        assert all(ENCRYPTED_PASSWORD not in repr(node.metadata) for node in nodes)

        # Broker done/progress callback payloads never contain the password.
        for blob in _published_body_blobs(broker_mock):
            assert ENCRYPTED_PASSWORD.encode("utf-8") not in blob
    finally:
        _force_delete(injector, collection, artifact)


def test_async_wrong_password_fails_task_without_partial_index(
    test_client: TestClient,
    injector: MockInjector,
    caplog: pytest.LogCaptureFixture,
) -> None:
    broker_mock = _configure_celery_scheduler(injector)
    collection = _new_collection("enc-async-wrong")
    artifact = "encrypted-frog-async-wrong"
    body = _async_body(collection, artifact, WRONG_PASSWORD)
    caplog.set_level(logging.DEBUG)

    try:
        with patch(
            "private_gpt.celery.base.create_application_injector",
            return_value=injector.test_injector,
        ):
            post_response = test_client.post(
                "/v1/artifacts/ingest/async", json=body.model_dump()
            )
            assert post_response.status_code == 200, post_response.text
            parse_task_id = post_response.json()["task_id"]

            parse_status = _poll_task(test_client, parse_task_id)
            assert parse_status["task_status"] == "FAILURE", parse_status
            error_result = str(parse_status["task_result"])
            assert "password is incorrect" in error_result.lower()
            assert WRONG_PASSWORD not in error_result
            assert ENCRYPTED_PASSWORD not in error_result

        assert _artifact_nodes(injector, collection, artifact) == []

        # The secret must not reach worker/request logs either.
        assert WRONG_PASSWORD not in caplog.text
        assert ENCRYPTED_PASSWORD not in caplog.text

        for blob in _published_body_blobs(broker_mock):
            assert WRONG_PASSWORD.encode("utf-8") not in blob
            assert ENCRYPTED_PASSWORD.encode("utf-8") not in blob
    finally:
        _force_delete(injector, collection, artifact)


def test_async_mid_index_failure_rolls_back(
    test_client: TestClient, injector: MockInjector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store-vectors task must fail and roll back when a batch write fails.

    Runs the Celery parse -> store pipeline with the async insert branch
    enabled. With the local Qdrant test backend ``async_add`` funnels into
    the synchronous ``add`` write path, so the failure is injected at that
    shared choke point after the first batch has been written.
    """
    from private_gpt.components.vector_store.patched_qdrant_store import (
        PatchedQdrantVectorStore,
    )
    from private_gpt.settings.settings import settings as global_settings

    # Exercise the `use_async=True` branch of IngestComponent.load_index in
    # the store task (the test profile otherwise defaults data.use_async to
    # False via settings.yaml).
    monkeypatch.setattr(global_settings().data, "use_async", True)

    broker_mock = _configure_celery_scheduler(injector)
    collection = _new_collection("enc-async-midfail")
    artifact = "encrypted-frog-async-midfail"
    body = _async_body(collection, artifact, ENCRYPTED_PASSWORD)

    original_add = PatchedQdrantVectorStore.add
    state = {"write_calls": 0, "first_batch_size": 0}

    def flaky_add(self, nodes, **kwargs):
        if nodes:
            state["write_calls"] += 1
            if state["write_calls"] == 1:
                state["first_batch_size"] = len(nodes)
                return original_add(self, nodes, **kwargs)
            raise RuntimeError("simulated async mid-index failure")
        return original_add(self, nodes, **kwargs)

    monkeypatch.setattr(PatchedQdrantVectorStore, "add", flaky_add)

    try:
        with patch(
            "private_gpt.celery.base.create_application_injector",
            return_value=injector.test_injector,
        ):
            post_response = test_client.post(
                "/v1/artifacts/ingest/async", json=body.model_dump()
            )
            assert post_response.status_code == 200, post_response.text
            parse_task_id = post_response.json()["task_id"]

            parse_status = _poll_task(test_client, parse_task_id)
            # Parsing + password unlock succeed; parse chains to store.
            assert parse_status["task_status"] == "SUCCESS", parse_status
            store_task_id = parse_status["task_result"]
            assert isinstance(store_task_id, str)

            store_status = _poll_task(test_client, store_task_id)
            assert store_status["task_status"] == "FAILURE", store_status
            assert "simulated async mid-index failure" in str(
                store_status["task_result"]
            )

        assert state["first_batch_size"] > 0
        assert _artifact_nodes(injector, collection, artifact) == []

        for blob in _published_body_blobs(broker_mock):
            assert ENCRYPTED_PASSWORD.encode("utf-8") not in blob
    finally:
        _force_delete(injector, collection, artifact)
