"""Tests for the keyword and hybrid search paths of `/v1/primitives/search`.

All tests run against fixed documents ingested into fixed collections. The
embedding model is the deterministic mock from `settings-test.yaml`, so
semantic (and therefore hybrid) rankings are stable across runs.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from private_gpt.chat.extensions.context_filter import ContextFilter
from private_gpt.components.chunk.models import Chunk
from private_gpt.server.ingest.model import IngestedDoc
from private_gpt.server.primitives.hybrid_search_service import (
    RETRIEVAL_SOURCES_KEY,
    HybridSearchService,
)
from private_gpt.server.primitives.primitives_service import SearchResponse
from tests.fixtures.ingest_helper import IngestHelper

COLLECTION = "keyword_hybrid_collection"
OTHER_COLLECTION = "keyword_hybrid_other_collection"

SALES_TEXT = (
    "Q3 2023 sales revenue grew strongly year over year. "
    "Sales revenue metrics improved across every region. "
    "The sales pipeline remains healthy for the next quarter."
)
HR_TEXT = (
    "The hiring policy updates vacation allowance for employees. "
    "Remote work guidelines are clarified for all teams."
)
# Contains the same keywords as the sales document, but lives in another
# collection and must never leak into results scoped to COLLECTION.
OTHER_COLLECTION_TEXT = "Sales revenue notes kept in a different collection."


@pytest.fixture
def ingested_documents(
    test_client: TestClient, ingest_helper: IngestHelper, tmp_path: Path
) -> None:
    sales_file = tmp_path / "sales_report.txt"
    sales_file.write_text(SALES_TEXT)
    hr_file = tmp_path / "hr_policy.txt"
    hr_file.write_text(HR_TEXT)
    other_file = tmp_path / "other_sales.txt"
    other_file.write_text(OTHER_COLLECTION_TEXT)

    ingest_helper.ingest_file(
        sales_file, artifact="sales_report", collection=COLLECTION
    )
    ingest_helper.ingest_file(hr_file, artifact="hr_policy", collection=COLLECTION)
    ingest_helper.ingest_file(
        other_file, artifact="other_sales", collection=OTHER_COLLECTION
    )


def _search(test_client: TestClient, body: dict) -> SearchResponse:
    response = test_client.post("/v1/primitives/search", json=body)
    assert response.status_code == 200
    return SearchResponse.model_validate(response.json())


@pytest.mark.usefixtures("ingested_documents")
def test_keyword_search_ranks_and_cites_sources(test_client: TestClient) -> None:
    result = _search(
        test_client,
        {
            "type": "keywords_search",
            "keywords": ["sales", "revenue"],
            "context_filter": {"collection": COLLECTION},
            "limit": 10,
        },
    )

    assert len(result.data) > 0
    # Only the sales document contains the keywords; the HR document and the
    # look-alike document in the other collection are excluded.
    assert {chunk.document.artifact for chunk in result.data} == {"sales_report"}
    # Ranking is by descending score.
    scores = [chunk.score for chunk in result.data]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0.0 for score in scores)
    # Every result keeps a traceable reference to its source document.
    for chunk in result.data:
        assert chunk.document.object == "ingest.document"
        assert chunk.document.doc_metadata is not None
        assert chunk.document.doc_metadata["file_name"] == "sales_report.txt"
    assert "sales" in result.data[0].text.lower()


@pytest.mark.usefixtures("ingested_documents")
def test_keyword_search_matches_only_filtered_artifacts(
    test_client: TestClient,
) -> None:
    result = _search(
        test_client,
        {
            "type": "keywords_search",
            # "sales" only appears in the sales document, "hiring" only in the
            # HR document: the artifact filter decides what is visible.
            "keywords": ["sales", "hiring"],
            "context_filter": {
                "collection": COLLECTION,
                "artifacts": ["hr_policy"],
            },
            "limit": 10,
        },
    )

    assert len(result.data) > 0
    assert {chunk.document.artifact for chunk in result.data} == {"hr_policy"}
    for chunk in result.data:
        assert "hiring" in chunk.text.lower()


@pytest.mark.usefixtures("ingested_documents")
def test_keyword_search_no_match_returns_empty_list(test_client: TestClient) -> None:
    result = _search(
        test_client,
        {
            "type": "keywords_search",
            "keywords": ["term-that-appears-nowhere"],
            "context_filter": {"collection": COLLECTION},
            "limit": 10,
        },
    )
    assert result.data == []


@pytest.mark.usefixtures("ingested_documents")
def test_keyword_search_filtered_artifact_without_match_returns_empty(
    test_client: TestClient,
) -> None:
    # "sales" exists in the collection but not in the filtered artifact: the
    # filter must win over the keyword match, not fall back to the whole
    # collection.
    result = _search(
        test_client,
        {
            "type": "keywords_search",
            "keywords": ["sales"],
            "context_filter": {
                "collection": COLLECTION,
                "artifacts": ["hr_policy"],
            },
            "limit": 10,
        },
    )
    assert result.data == []


@pytest.mark.usefixtures("ingested_documents")
def test_keyword_search_respects_limit(test_client: TestClient) -> None:
    result = _search(
        test_client,
        {
            "type": "keywords_search",
            "keywords": ["sales", "revenue"],
            "context_filter": {"collection": COLLECTION},
            "limit": 1,
        },
    )
    assert len(result.data) == 1


@pytest.mark.usefixtures("ingested_documents")
def test_hybrid_search_merges_dedupes_and_keeps_provenance(
    test_client: TestClient,
) -> None:
    result = _search(
        test_client,
        {
            "type": "hybrid_search",
            "text": "quarterly sales revenue growth",
            "keywords": ["sales", "revenue"],
            "context_filter": {"collection": COLLECTION},
            "limit": 10,
        },
    )

    assert len(result.data) > 0
    # Stable deduplication: each chunk appears at most once.
    ids = [chunk.id for chunk in result.data]
    assert len(ids) == len(set(ids))
    # Fused ranking is by descending score.
    scores = [chunk.score for chunk in result.data]
    assert scores == sorted(scores, reverse=True)
    # The document from the other collection never leaks in.
    artifacts = {chunk.document.artifact for chunk in result.data}
    assert "other_sales" not in artifacts
    # Every result records which retrieval paths produced it and keeps a
    # traceable reference to its source document.
    for chunk in result.data:
        assert chunk.metadata is not None
        sources = chunk.metadata[RETRIEVAL_SOURCES_KEY]
        assert sources
        assert set(sources) <= {"semantic", "keyword"}
        assert chunk.document.artifact
        assert chunk.document.doc_metadata is not None
        assert "file_name" in chunk.document.doc_metadata
    # The keyword path matched the sales document, so it must be represented.
    assert any(
        "keyword" in chunk.metadata[RETRIEVAL_SOURCES_KEY] for chunk in result.data
    )


@pytest.mark.usefixtures("ingested_documents")
def test_hybrid_search_respects_artifact_filter(test_client: TestClient) -> None:
    result = _search(
        test_client,
        {
            "type": "hybrid_search",
            "text": "sales revenue growth",
            "keywords": ["sales", "hiring"],
            "context_filter": {
                "collection": COLLECTION,
                "artifacts": ["hr_policy"],
            },
            "limit": 10,
        },
    )

    assert len(result.data) > 0
    assert {chunk.document.artifact for chunk in result.data} == {"hr_policy"}


@pytest.mark.usefixtures("ingested_documents")
def test_hybrid_search_empty_when_no_candidate_matches(
    test_client: TestClient,
) -> None:
    # An empty text yields no semantic candidates (same semantics as the
    # semantic search path) and the keyword matches nothing.
    result = _search(
        test_client,
        {
            "type": "hybrid_search",
            "text": "",
            "keywords": ["term-that-appears-nowhere"],
            "context_filter": {"collection": COLLECTION},
            "limit": 10,
        },
    )
    assert result.data == []


@pytest.mark.usefixtures("ingested_documents")
def test_hybrid_search_respects_limit(test_client: TestClient) -> None:
    result = _search(
        test_client,
        {
            "type": "hybrid_search",
            "text": "quarterly sales revenue growth",
            "keywords": ["sales", "revenue"],
            "context_filter": {"collection": COLLECTION},
            "limit": 1,
        },
    )
    assert len(result.data) == 1


def _chunk(chunk_id: str, score: float) -> Chunk:
    return Chunk(
        object="context.chunk",
        id=chunk_id,
        score=score,
        document=IngestedDoc(
            object="ingest.document", artifact="artifact", doc_metadata={}
        ),
        text=f"text of {chunk_id}",
    )


def test_reciprocal_rank_fusion_dedupes_and_ranks_stably() -> None:
    semantic_service = MagicMock()
    semantic_service.retrieve_semantic_relevant.return_value = [
        _chunk("x", 0.9),
        _chunk("y", 0.8),
    ]
    keyword_service = MagicMock()
    keyword_service.retrieve_keyword_relevant.return_value = [
        _chunk("y", 0.5),
        _chunk("z", 0.4),
    ]
    service = HybridSearchService(semantic_service, keyword_service)

    chunks = service.retrieve_hybrid_relevant(
        text="query",
        keywords=["keyword"],
        context_filter=ContextFilter(collection="collection"),
        limit=10,
    )

    # "y" is in both lists and fuses to the top; each chunk appears once.
    assert [chunk.id for chunk in chunks] == ["y", "x", "z"]
    assert chunks[0].metadata[RETRIEVAL_SOURCES_KEY] == ["semantic", "keyword"]
    assert chunks[1].metadata[RETRIEVAL_SOURCES_KEY] == ["semantic"]
    assert chunks[2].metadata[RETRIEVAL_SOURCES_KEY] == ["keyword"]
    # Source citations survive the fusion.
    assert all(chunk.document.artifact == "artifact" for chunk in chunks)


def test_reciprocal_rank_fusion_limit_and_empty() -> None:
    semantic_service = MagicMock()
    semantic_service.retrieve_semantic_relevant.return_value = [
        _chunk("x", 0.9),
        _chunk("y", 0.8),
    ]
    keyword_service = MagicMock()
    keyword_service.retrieve_keyword_relevant.return_value = [_chunk("z", 0.4)]
    service = HybridSearchService(semantic_service, keyword_service)

    chunks = service.retrieve_hybrid_relevant(
        text="query",
        keywords=["keyword"],
        context_filter=ContextFilter(collection="collection"),
        limit=2,
    )
    assert len(chunks) == 2

    semantic_service.retrieve_semantic_relevant.return_value = []
    keyword_service.retrieve_keyword_relevant.return_value = []
    assert (
        service.retrieve_hybrid_relevant(
            text="",
            keywords=["keyword"],
            context_filter=ContextFilter(collection="collection"),
            limit=10,
        )
        == []
    )


def test_hybrid_search_does_not_swallow_path_failures() -> None:
    # A failing retrieval path must surface an error instead of silently
    # degrading to partial (potentially unfiltered) results.
    semantic_service = MagicMock()
    semantic_service.retrieve_semantic_relevant.side_effect = RuntimeError("boom")
    keyword_service = MagicMock()
    keyword_service.retrieve_keyword_relevant.return_value = [_chunk("z", 0.4)]
    service = HybridSearchService(semantic_service, keyword_service)

    with pytest.raises(RuntimeError, match="boom"):
        service.retrieve_hybrid_relevant(
            text="query",
            keywords=["keyword"],
            context_filter=ContextFilter(collection="collection"),
            limit=10,
        )
