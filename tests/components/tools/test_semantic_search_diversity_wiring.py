from types import SimpleNamespace
from unittest.mock import MagicMock

from llama_index.core.postprocessor import SimilarityPostprocessor

from private_gpt.components.node_store.node_store_component import (
    NodeStoreComponent,
)
from private_gpt.components.postprocessor.source_diversity import (
    SourceDiversityPostProcessor,
)
from private_gpt.components.postprocessor.tree_expansion.tree_expansion_replacement_post_processor import (
    TreeExpansionReplacementPostProcessor,
)
from private_gpt.components.tools.builders.semantic_search_builder import (
    SemanticSearchToolBuilder,
)
from private_gpt.settings.settings import RetrievalSettings


def _builder(retrieval: RetrievalSettings) -> SemanticSearchToolBuilder:
    builder = SemanticSearchToolBuilder.__new__(SemanticSearchToolBuilder)
    builder.settings = SimpleNamespace(
        retrieval=retrieval,
        chat=SimpleNamespace(maximum_context_length=None),
    )
    builder.node_store_component = MagicMock(spec=NodeStoreComponent)
    return builder


def _postprocessors(retrieval: RetrievalSettings) -> list:
    builder = _builder(retrieval)
    return list(
        builder._node_postprocessors_fn(
            llm=SimpleNamespace(
                metadata=SimpleNamespace(context_window=4096),
            ),
            tokenizer=MagicMock(),
            context_filter=SimpleNamespace(collection="test-collection"),
            similarity_cutoff=0.4,
            token_limit=1000,
        )
    )


def test_diversity_postprocessor_absent_when_disabled() -> None:
    processors = _postprocessors(RetrievalSettings(max_artifact_share=None))

    assert not any(
        isinstance(processor, SourceDiversityPostProcessor) for processor in processors
    )
    # The rest of the chain is untouched.
    assert any(
        isinstance(processor, SimilarityPostprocessor) for processor in processors
    )
    assert any(
        isinstance(processor, TreeExpansionReplacementPostProcessor)
        for processor in processors
    )


def test_diversity_postprocessor_wired_between_filter_and_expansion() -> None:
    retrieval = RetrievalSettings(max_artifact_share=0.4, min_nodes_per_artifact=2)

    processors = _postprocessors(retrieval)

    types_in_order = [type(processor) for processor in processors]
    assert types_in_order == [
        SimilarityPostprocessor,
        SourceDiversityPostProcessor,
        TreeExpansionReplacementPostProcessor,
    ]

    diversity = processors[1]
    assert diversity.max_artifact_share == 0.4
    assert diversity.min_nodes_per_artifact == 2


def test_empty_string_setting_parses_as_disabled() -> None:
    # The YAML env loader yields "" for an unset optional variable.
    retrieval = RetrievalSettings.model_validate(
        RetrievalSettings(max_artifact_share=None).model_dump()
    )
    assert retrieval.max_artifact_share is None

    retrieval = RetrievalSettings(max_artifact_share="")
    assert retrieval.max_artifact_share is None
