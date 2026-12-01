from typing import Any

from injector import inject, singleton

from private_gpt.chat.extensions.context_filter import ContextFilter
from private_gpt.components.chunk.models import Chunk
from private_gpt.server.primitives.keyword_search_service import KeywordSearchService
from private_gpt.server.primitives.semantic_search_service import SemanticSearchService

#: Reciprocal rank fusion constant (standard default from the RRF paper).
RRF_K = 60

#: Metadata key recording which retrieval paths produced a hybrid result.
RETRIEVAL_SOURCES_KEY = "retrieval_sources"


@singleton
class HybridSearchService:
    """Hybrid search combining semantic and keyword retrieval.

    Both paths run under the same context filter and their candidates are
    fused with reciprocal rank fusion (RRF): duplicates are merged into a
    single result, ranking is deterministic, and each result keeps track of
    the retrieval paths that surfaced it. A failure in either path is
    propagated to the caller, never silently replaced by unfiltered results.
    """

    @inject
    def __init__(
        self,
        semantic_search_service: SemanticSearchService,
        keyword_search_service: KeywordSearchService,
    ) -> None:
        self.semantic_search_service = semantic_search_service
        self.keyword_search_service = keyword_search_service

    def retrieve_hybrid_relevant(
        self,
        text: str,
        keywords: list[str],
        context_filter: ContextFilter,
        limit: int = 10,
        expand: bool = False,
        token_limit: int | None = None,
        validate: bool = True,
    ) -> list[Chunk]:
        """Retrieve chunks combining semantic similarity and keyword matching.

        Mirrors the semantics of semantic search: results are capped at
        `limit` and a query matching nothing returns an empty list.
        """
        semantic_chunks = self.semantic_search_service.retrieve_semantic_relevant(
            text=text,
            context_filter=context_filter,
            limit=limit,
            expand=expand,
            token_limit=token_limit,
            validate=validate,
        )
        keyword_chunks = self.keyword_search_service.retrieve_keyword_relevant(
            keywords=keywords,
            context_filter=context_filter,
            limit=limit,
            expand=expand,
            token_limit=token_limit,
            validate=validate,
        )
        return self._reciprocal_rank_fusion(
            [("semantic", semantic_chunks), ("keyword", keyword_chunks)], limit
        )

    @staticmethod
    def _reciprocal_rank_fusion(
        ranked_sources: list[tuple[str, list[Chunk]]], limit: int
    ) -> list[Chunk]:
        """Merge ranked chunk lists into one, deduplicated and stably ranked."""
        fused: dict[str, dict[str, Any]] = {}
        for source, chunks in ranked_sources:
            for rank, chunk in enumerate(chunks, start=1):
                key = (
                    chunk.id
                    if chunk.id is not None
                    else f"{chunk.document.artifact}:{chunk.text}"
                )
                entry = fused.setdefault(
                    key,
                    {"chunk": chunk, "score": 0.0, "best_rank": rank, "sources": []},
                )
                entry["score"] += 1.0 / (RRF_K + rank)
                entry["best_rank"] = min(entry["best_rank"], rank)
                if source not in entry["sources"]:
                    entry["sources"].append(source)

        # Deterministic ranking: fused score, then best individual rank, then id.
        merged = sorted(
            fused.values(),
            key=lambda entry: (
                -entry["score"],
                entry["best_rank"],
                str(entry["chunk"].id),
            ),
        )

        results: list[Chunk] = []
        for entry in merged[:limit]:
            chunk = entry["chunk"]
            chunk.score = entry["score"]
            metadata = dict(chunk.metadata) if chunk.metadata else {}
            metadata[RETRIEVAL_SOURCES_KEY] = list(entry["sources"])
            chunk.metadata = metadata
            results.append(chunk)
        return results
