import logging
import math
from collections import defaultdict

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle
from pydantic import Field, model_validator

from private_gpt.components.ingest.metadata_helper import MetadataKeys

logger = logging.getLogger(__name__)


class SourceDiversityPostProcessor(BaseNodePostprocessor):
    """Limit the contiguous share of retrieved nodes coming from one artifact.

    Adjacent chunks of the same long document frequently occupy the whole
    ``top_k`` window, pushing evidence from other relevant artifacts out before
    the RAG context is built. This postprocessor enforces a configurable
    per-artifact cap while preserving:

    * the filtering performed upstream (nodes are only removed from the
      constrained prefix, never added beyond the incoming list),
    * the score order within every source (the score-ordered input is walked
      in order, so a lower-score node of an artifact never overtakes a
      higher-score node of the same artifact),
    * the ``token_limit`` enforced downstream (this component does not expand
      or rewrite any node; the diversified prefix is precisely what the
      token-budget truncation consumes first).

    The output has two phases:

    1. Constrained selection — the score-ordered input is walked once and a
       node is accepted only while its artifact has not reached the cap, so no
       contiguous same-artifact run in this prefix exceeds the cap.
    2. Backfill — when distinct sources are insufficient to fill the window,
       deferred high-score nodes are readmitted in score order after the
       diversified prefix, so recall is not lost but cannot crowd the
       diversified evidence out of the token-budgeted head.

    The postprocessor never mutates node objects or their identifiers: every
    returned item is the exact same ``NodeWithScore`` instance received in
    input, so citations keep pointing at the original node regardless of any
    subsequent short-ID transformation.
    """

    max_artifact_share: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Maximum fraction of the retained nodes that may originate from a "
            "single artifact. None (or 1.0) disables the constraint."
        ),
    )
    min_nodes_per_artifact: int = Field(
        default=1,
        ge=1,
        description=(
            "Minimum number of nodes guaranteed per artifact when a fractional "
            "share would round the cap down to zero."
        ),
    )
    artifact_metadata_key: str = Field(
        default=MetadataKeys.ARTIFACT_ID.value,
        description="Metadata key holding the artifact identifier on each node.",
    )

    @model_validator(mode="after")
    def _validate_config(self) -> "SourceDiversityPostProcessor":
        if self.max_artifact_share is not None and self.max_artifact_share <= 0:
            raise ValueError("max_artifact_share must be strictly positive or None")
        return self

    @property
    def enabled(self) -> bool:
        return self.max_artifact_share is not None and self.max_artifact_share < 1.0

    def _artifact_id(self, node: NodeWithScore) -> str | None:
        value = node.node.metadata.get(self.artifact_metadata_key)
        if value is None:
            return None
        return str(value)

    def _cap_for(self, total_nodes: int) -> int:
        assert self.max_artifact_share is not None
        fractional_cap = math.floor(total_nodes * self.max_artifact_share)
        return max(self.min_nodes_per_artifact, fractional_cap)

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        if not nodes or not self.enabled:
            return list(nodes)

        total_nodes = len(nodes)
        cap = self._cap_for(total_nodes)
        logger.debug(
            "Enforcing source diversity: %d nodes, max_artifact_share=%s, cap=%d",
            total_nodes,
            self.max_artifact_share,
            cap,
        )

        # Stage 1 (constrained selection): walk the input in score order and
        # accept a node only while its artifact has not reached the cap. This
        # bounds every contiguous same-artifact run in the output prefix and
        # gives every other artifact's high-score nodes room before any
        # backfilling happens.
        counts: dict[str | None, int] = defaultdict(int)
        chosen: list[int] = []
        deferred: list[int] = []
        for index, node in enumerate(nodes):
            artifact_id = self._artifact_id(node)
            if counts[artifact_id] < cap:
                chosen.append(index)
                counts[artifact_id] += 1
            else:
                deferred.append(index)

        # Stage 2 (backfill): slots only remain when distinct sources were
        # insufficient to fill them under the cap. Readmit the deferred
        # high-score nodes in score order after the diversified prefix rather
        # than shrinking the result; they cannot push diversified nodes out
        # of the token-budgeted head of the list.
        chosen.extend(deferred)

        # No node is mutated or rebuilt, so citations keep resolving against
        # the original node identities.
        return [nodes[index] for index in chosen]
