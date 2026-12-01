import re

from injector import inject, singleton
from llama_index.core.schema import BaseNode, NodeWithScore

from private_gpt.chat.extensions.context_filter import ContextFilter
from private_gpt.components.chunk.models import Chunk
from private_gpt.components.node_store.node_store_component import NodeStoreComponent
from private_gpt.components.readers.nodes import TreeNode
from private_gpt.components.readers.nodes.tree_node import TreeMetadataMode
from private_gpt.server.primitives.semantic_search_service import SemanticSearchService


def _node_text(node: BaseNode) -> str:
    """Extract the same user-facing text that is returned in the chunk."""
    if isinstance(node, TreeNode):
        return node.get_content(TreeMetadataMode.USER)
    return node.get_content()


def _keyword_score(text: str, keywords: list[str]) -> tuple[float, int]:
    """Score a text against a list of keywords.

    Returns a (score, occurrences) tuple. The score combines keyword coverage
    (fraction of distinct keywords found) with a saturating term-frequency
    factor, and is always in the [0.0, 1.0) range. A text matching none of the
    keywords scores 0.0.
    """
    matched = 0
    occurrences = 0
    for keyword in keywords:
        count = len(re.findall(re.escape(keyword), text, flags=re.IGNORECASE))
        if count:
            matched += 1
            occurrences += count
    if matched == 0:
        return 0.0, 0
    coverage = matched / len(keywords)
    score = coverage * occurrences / (occurrences + 1)
    return score, occurrences


@singleton
class KeywordSearchService:
    """Keyword (exact term) search over the ingested chunks of a collection.

    Candidates are always scoped by the context filter (collection, artifacts
    and metadata filters); chunks outside the filter are never scored, so a
    query can never leak unfiltered results from other collections or
    artifacts.
    """

    @inject
    def __init__(
        self,
        node_store_component: NodeStoreComponent,
        semantic_search_service: SemanticSearchService,
    ) -> None:
        self.node_store_component = node_store_component
        self.semantic_search_service = semantic_search_service

    def retrieve_keyword_relevant(
        self,
        keywords: list[str],
        context_filter: ContextFilter,
        limit: int = 10,
        expand: bool = False,
        token_limit: int | None = None,
        validate: bool = True,
    ) -> list[Chunk]:
        """Retrieve chunks containing the given keywords, best matches first.

        Mirrors the semantics of semantic search: results are capped at
        `limit` and a query matching nothing returns an empty list.
        """
        keywords = [keyword.strip() for keyword in keywords if keyword.strip()]
        if not keywords or limit < 1:
            return []

        collection = context_filter.collection
        # If artifacts are provided, verify the related required indexes are
        # ready or throw an error
        if validate:
            self.semantic_search_service.validate_artifacts(context_filter)

        candidate_nodes = self.node_store_component.filtered_nodes(
            collection,
            artifacts=context_filter.artifacts,
            filter_dicts=context_filter.metadata_filter,
        )

        scored_nodes: list[tuple[BaseNode, float, int]] = []
        for node in candidate_nodes:
            score, occurrences = _keyword_score(_node_text(node), keywords)
            if score > 0.0:
                scored_nodes.append((node, score, occurrences))

        # Deterministic ranking: score, then raw occurrences, then node id.
        scored_nodes.sort(key=lambda item: (-item[1], -item[2], item[0].id_))

        chunks: list[Chunk] = []
        for node, score, _ in scored_nodes[:limit]:
            node_with_score = NodeWithScore(node=node, score=score)
            chunk = Chunk.from_node(node_with_score)
            if expand:
                chunk.previous_texts, chunk.next_texts = (
                    self.semantic_search_service.expand_node(
                        node_with_score, collection, token_limit=token_limit
                    )
                )
            chunks.append(chunk)
        return chunks
