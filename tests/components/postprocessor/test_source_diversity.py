import pytest
from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode
from pydantic import ValidationError

from private_gpt.components.engines.citations.types import Document
from private_gpt.components.ingest.metadata_helper import (
    MetadataFlags,
    MetadataKeys,
)
from private_gpt.components.postprocessor.source_diversity import (
    SourceDiversityPostProcessor,
)

ARTIFACT_A = "artifact-aaaa"
ARTIFACT_B = "artifact-bbbb"
ARTIFACT_KEY = MetadataKeys.ARTIFACT_ID.value


def _make_node(node_id: str, artifact_id: str, score: float) -> NodeWithScore:
    return NodeWithScore(
        node=TextNode(
            text=f"content of {node_id}",
            id_=node_id,
            metadata={ARTIFACT_KEY: artifact_id},
        ),
        score=score,
    )


def _two_document_similarity_list() -> list[NodeWithScore]:
    """Fixed similarity list over two documents.

    Document A contributes the first eight (highest scoring) adjacent chunks,
    document B only has two lower scoring chunks. Without a diversity
    constraint, a top_k window smaller than ten is entirely occupied by A.
    """
    nodes = [_make_node(f"a-{i}", ARTIFACT_A, score=0.95 - i * 0.01) for i in range(8)]
    nodes.extend(
        [
            _make_node("b-0", ARTIFACT_B, score=0.86),
            _make_node("b-1", ARTIFACT_B, score=0.85),
        ]
    )
    return nodes


def _artifact_ids(nodes: list[NodeWithScore]) -> list[str]:
    return [node.node.metadata[ARTIFACT_KEY] for node in nodes]


def test_disabled_returns_input_unchanged() -> None:
    nodes = _two_document_similarity_list()

    result = SourceDiversityPostProcessor(max_artifact_share=None).postprocess_nodes(
        nodes
    )

    assert result == nodes
    assert _artifact_ids(result) == [ARTIFACT_A] * 8 + [ARTIFACT_B] * 2


def test_share_one_is_effectively_disabled() -> None:
    nodes = _two_document_similarity_list()

    result = SourceDiversityPostProcessor(max_artifact_share=1.0).postprocess_nodes(
        nodes
    )

    assert [node.node_id for node in result] == [node.node_id for node in nodes]


def test_invalid_share_rejected() -> None:
    with pytest.raises(ValidationError):
        SourceDiversityPostProcessor(max_artifact_share=0.0)


def test_diversity_constraint_raises_source_coverage() -> None:
    # The retriever hands the full candidate list (top_k=10) to the
    # postprocessor chain. The first 8 hits are adjacent chunks of document A;
    # without diversity, an 8-node context window would contain A alone.
    candidates = _two_document_similarity_list()
    assert len(candidates) == 10

    baseline_window = candidates[:8]
    assert {node.node.metadata[ARTIFACT_KEY] for node in baseline_window} == {
        ARTIFACT_A
    }

    processor = SourceDiversityPostProcessor(max_artifact_share=0.5)
    result = processor.postprocess_nodes(candidates)

    # Both documents must now be represented, and no node is added or lost.
    assert len(result) == len(candidates)
    result_artifacts = _artifact_ids(result)
    assert set(result_artifacts) == {ARTIFACT_A, ARTIFACT_B}
    # The cap (floor(10 * 0.5) = 5) bounds each artifact in the constrained
    # prefix: five A chunks survive there, both B chunks join it, and the
    # three excess A chunks are pushed to the backfill tail.
    assert result_artifacts == ([ARTIFACT_A] * 5 + [ARTIFACT_B] * 2 + [ARTIFACT_A] * 3)
    # The 8-node window feeding context construction now covers both sources.
    window_after = result[:8]
    assert {node.node.metadata[ARTIFACT_KEY] for node in window_after} == {
        ARTIFACT_A,
        ARTIFACT_B,
    }
    assert _artifact_ids(window_after).count(ARTIFACT_B) == 2
    assert _artifact_ids(window_after).count(ARTIFACT_A) == 6


def test_constraint_cannot_invent_sources_outside_the_input() -> None:
    # When the retriever already truncated the window to A-only chunks, the
    # postprocessor must backfill instead of dropping nodes or fabricating
    # evidence from another artifact.
    window = _two_document_similarity_list()[:8]
    assert {node.node.metadata[ARTIFACT_KEY] for node in window} == {ARTIFACT_A}

    result = SourceDiversityPostProcessor(max_artifact_share=0.5).postprocess_nodes(
        window
    )

    assert len(result) == len(window)
    assert _artifact_ids(result) == [ARTIFACT_A] * 8


def test_score_order_is_preserved_within_each_phase() -> None:
    nodes = _two_document_similarity_list()
    processor = SourceDiversityPostProcessor(max_artifact_share=0.5)

    result = processor.postprocess_nodes(nodes)

    # No lower-scored node overtakes a higher-scored node of the same source.
    for artifact_id in (ARTIFACT_A, ARTIFACT_B):
        artifact_scores = [
            node.score
            for node in result
            if node.node.metadata[ARTIFACT_KEY] == artifact_id
        ]
        assert artifact_scores == sorted(artifact_scores, reverse=True)

    # The constrained prefix and the backfill tail are each score-ordered.
    prefix = [
        node
        for node in result
        if node.node_id.startswith(("a-0", "a-1", "a-2", "a-3", "a-4", "b-"))
    ]
    assert [node.score for node in prefix] == sorted(
        (node.score for node in prefix), reverse=True
    )

    # Every input node appears exactly once in the output.
    assert sorted(node.node_id for node in result) == sorted(
        node.node_id for node in nodes
    )


def test_backfill_when_sources_are_insufficient() -> None:
    # Only one artifact is available: the cap cannot diversify anything, so
    # every high-score node must be backfilled rather than dropped.
    nodes = _two_document_similarity_list()[:6]
    for node in nodes:
        node.node.metadata[ARTIFACT_KEY] = ARTIFACT_A

    processor = SourceDiversityPostProcessor(max_artifact_share=0.5)
    result = processor.postprocess_nodes(nodes)

    assert len(result) == 6
    assert all(node.node.metadata[ARTIFACT_KEY] == ARTIFACT_A for node in result)
    assert [node.node_id for node in result] == [node.node_id for node in nodes]


def test_partial_backfill_keeps_other_artifact_first() -> None:
    # 8 nodes from A, 2 from B; cap at 50% of 10 => 5 per artifact.
    # B can only fill 2 slots, so three A nodes are readmitted via backfill
    # after the diversified prefix: no node is lost.
    nodes = _two_document_similarity_list()
    processor = SourceDiversityPostProcessor(max_artifact_share=0.5)

    result = processor.postprocess_nodes(nodes)

    assert len(result) == 10
    artifacts = _artifact_ids(result)
    assert artifacts == ([ARTIFACT_A] * 5 + [ARTIFACT_B] * 2 + [ARTIFACT_A] * 3)
    # The backfill tail keeps score order (a-5 > a-6 > a-7).
    tail = result[7:]
    assert [node.node_id for node in tail] == ["a-5", "a-6", "a-7"]


def test_min_nodes_per_artifact_avoids_zero_cap() -> None:
    # A 25% share over 6 nodes would floor to 1 anyway; use a list of 10 with
    # a small share to exercise the floor/minimum interplay.
    nodes = _two_document_similarity_list()
    processor = SourceDiversityPostProcessor(
        max_artifact_share=0.05, min_nodes_per_artifact=1
    )

    result = processor.postprocess_nodes(nodes)

    # Cap is max(1, floor(10 * 0.05)) = 1 per artifact during selection; the
    # rest backfills, and nothing is lost.
    assert len(result) == len(nodes)
    assert set(_artifact_ids(result)) == {ARTIFACT_A, ARTIFACT_B}


def test_nodes_without_artifact_id_are_grouped() -> None:
    nodes = [
        NodeWithScore(
            node=TextNode(text=f"unknown-{i}", id_=f"u-{i}", metadata={}),
            score=0.9 - i * 0.01,
        )
        for i in range(4)
    ]
    processor = SourceDiversityPostProcessor(max_artifact_share=0.5)

    result = processor.postprocess_nodes(nodes)

    # A single unknown source cannot be diversified; backfill keeps all nodes.
    assert len(result) == 4
    assert [node.node_id for node in result] == [node.node_id for node in nodes]


def test_empty_input_returns_empty_list() -> None:
    processor = SourceDiversityPostProcessor(max_artifact_share=0.5)
    assert processor.postprocess_nodes([]) == []


def test_citations_still_resolve_to_original_nodes() -> None:
    """Diversity reranking must not break the node -> citation mapping.

    The postprocessor runs before short IDs are assigned; we emulate that
    pipeline stage here and verify that every citation produced from a
    retained node still points at the same original node and artifact, even
    though the short ID is derived from the node's new position.
    """
    nodes = _two_document_similarity_list()
    processor = SourceDiversityPostProcessor(max_artifact_share=0.5)
    reranked = processor.postprocess_nodes(nodes)

    # Emulate init_nodes_with_shorter_ids without the term extractor: assign
    # positional short IDs exactly as the retrieval workflow would.
    for index, node in enumerate(reranked):
        node.node.metadata[MetadataFlags.SHORTER_ID.value] = f"{index:04d}"

    identity_before = {
        node.node_id: (
            node.node.metadata[ARTIFACT_KEY],
            node.node.get_content(MetadataMode.LLM),
        )
        for node in nodes
    }

    documents = [Document.from_node(node) for node in reranked]

    assert len(documents) == len(reranked)
    for node, document in zip(reranked, documents, strict=True):
        # The citation document is bound to the original node identity...
        assert document.id_ == node.node_id
        # ...and to the artifact the node actually came from, so short IDs
        # cannot cross sources.
        assert document.document_id == node.node.metadata[ARTIFACT_KEY]
        assert document.document_id == identity_before[node.node_id][0]
        # The cited text is the original node's content; metadata prefixes
        # added by the framework are identical on both sides of the pipeline.
        assert document.text == node.node.get_content(MetadataMode.LLM)
        assert node.node_id in identity_before

    # Short IDs are unique within the reranked window.
    short_ids = [doc.shorter_id for doc in documents]
    assert len(set(short_ids)) == len(short_ids)

    # The B document's citation really maps back to a B-origin node.
    b_documents = [doc for doc in documents if doc.document_id == ARTIFACT_B]
    assert len(b_documents) == 2
    b_source_nodes = {
        node.node_id for node in reranked if node.node_id.startswith("b-")
    }
    assert {doc.id_ for doc in b_documents} == b_source_nodes


def test_postprocessor_does_not_mutate_input_nodes() -> None:
    nodes = _two_document_similarity_list()
    snapshot = [
        (
            node.node_id,
            dict(node.node.metadata),
            node.node.get_content(),
            node.score,
        )
        for node in nodes
    ]

    SourceDiversityPostProcessor(max_artifact_share=0.5).postprocess_nodes(nodes)

    assert snapshot == [
        (
            node.node_id,
            dict(node.node.metadata),
            node.node.get_content(),
            node.score,
        )
        for node in nodes
    ]


def test_async_path_matches_sync_path() -> None:
    import asyncio

    nodes = _two_document_similarity_list()
    processor = SourceDiversityPostProcessor(max_artifact_share=0.5)

    sync_result = processor.postprocess_nodes(nodes)
    async_result = asyncio.run(processor.apostprocess_nodes(nodes))

    assert [node.node_id for node in async_result] == [
        node.node_id for node in sync_result
    ]
