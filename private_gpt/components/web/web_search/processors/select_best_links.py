import asyncio
import logging
import time
from asyncio import CancelledError
from typing import TYPE_CHECKING, Any

from llama_index.core import PromptTemplate
from pydantic import BaseModel

from private_gpt.components.llm.llm_component import LLMComponent
from private_gpt.components.llm.llm_helper import (
    get_async_tokenizer_fn,
    get_tokenizer_fn,
)
from private_gpt.components.llm.tokenizers.tokenizer_base import (
    AsyncTokenizerBase,
    TokenizerBase,
)
from private_gpt.components.tools.builders.summary_builder import (
    SummarizeWorkflowBuilder,
)
from private_gpt.components.web.web_scraper_service import (
    WebScraperService,
)
from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.processors.base import (
    BaseWebSearchResultProcessor,
)
from private_gpt.settings.settings import (
    Settings,
    WebSearchParams,
    settings,
)
from private_gpt.utils.tokens import async_tokenizer

if TYPE_CHECKING:
    from asyncio import Task

    from private_gpt.components.web.web_scraper_service import (
        WebScraperResult,
    )

debug_mode = settings().server.debug_mode
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG if debug_mode else logging.INFO)


class RelevanceOutput(BaseModel):
    relevant: bool


MAX_TOKEN_RATIO = 0.9

# The relevance classifier only answers with a structured {relevant: bool},
# so reserve a small fixed output budget instead of letting the backend
# default to "context window - prompt".
RELEVANCE_MAX_OUTPUT_TOKENS = 64

# Fraction of the content budget that a token-aware cut may give up to end on
# a natural boundary (line break or whitespace).
BOUNDARY_SNAP_MAX_LOSS = 0.2

# Appended to content that had to be shortened so a truncated page is never
# mistaken for the whole page.
TRUNCATION_MARKER = (
    "\n\n[... content truncated to fit the model context window "
    "(kept {kept} of {total} tokens) ...]"
)

# Extra shrink steps, each dropping ~15% of the token budget, if re-measuring
# the composed prompt still exceeds the budget (tokenizers are not perfectly
# additive across boundaries).
SHRINK_FACTOR = 0.85
MAX_SHRINK_ATTEMPTS = 5

# Upper bound on tokenizer probes when locating a content cut point. Token
# count grows roughly linearly with characters, so interpolation converges
# in a handful of probes even for a remote tokenizer (one request per probe).
MAX_TRUNCATION_PROBES = 10


class SelectBestLinks(BaseWebSearchResultProcessor):
    _scraper_service: WebScraperService
    _llm_component: LLMComponent
    _summary_builder: SummarizeWorkflowBuilder
    _params: WebSearchParams = WebSearchParams()
    _max_tokens: int = 0

    def __init__(
        self,
        settings: Settings,
        scraper_service: WebScraperService,
        llm_component: LLMComponent,
        summary_builder: SummarizeWorkflowBuilder,
    ) -> None:
        super().__init__()
        self._settings = settings
        self._scraper_service = scraper_service
        self._llm_component = llm_component
        self._summary_builder = summary_builder
        self._init_params()

    async def validate(self) -> None:
        if not self._scraper_service.is_initialized:
            raise ValueError(
                "Web fetching is not properly initialized or it is disabled. "
                "Since Web Search depends on web fetching to retrieve content, "
                "the Web Search functionality cannot operate correctly. "
                "Consider enabling web fetching in settings."
            )

    async def process_results(
        self,
        query: str,
        results: list[WebSearchResult],
        model_id: str | None = None,
    ) -> list[WebSearchResult]:
        start = time.perf_counter()
        max_tokens = int(
            (
                self._settings.web_search.context_token
                or self._llm_component.metadata(model_id).context_window
            )
            * MAX_TOKEN_RATIO
        )
        token_limit = max_tokens / self._params.num_references

        scrape_queue: asyncio.Queue[WebSearchResult | None] = asyncio.Queue()
        summary_queue: asyncio.PriorityQueue[tuple[float, WebSearchResult | None]] = (
            asyncio.PriorityQueue()
        )
        is_finished_queue: asyncio.Queue[asyncio.Event | None] = asyncio.Queue()

        scraped_results: list[WebSearchResult] = []
        final_selection: list[WebSearchResult] | None = None

        for res in results[: self._settings.web_search.num_links]:
            await scrape_queue.put(res)
            scraped_results.append(res)

        for _ in range(self._params.num_concurrent_consumers):
            await scrape_queue.put(None)

        async def scrape_worker() -> None:
            while True:
                res = await scrape_queue.get()
                if res is None:
                    break
                try:
                    await self._scrape_url(res)
                    if not res.is_in_error:
                        is_relevance = (
                            await self._validate_relevance(query, res, model_id)
                            or False
                        )
                        if is_relevance:
                            copy = WebSearchResult.model_validate(res.model_dump())
                            copy.is_relevant = True
                            copy.tokens = len(
                                await async_tokenizer(
                                    res.content or "",
                                    tokenizer_fn=self._llm_component.get_tokenizer(
                                        model_id
                                    ),
                                )
                            )
                            scraped_results[scraped_results.index(res)] = copy

                            priority = self._compute_priority(copy, max_tokens)
                            await summary_queue.put((priority, copy))
                except Exception as e:
                    logger.debug(f"Error processing {res.url}: {e}")
                    res.is_in_error = True
                finally:
                    await is_finished_queue.put(asyncio.Event())

        async def summary_worker() -> None:
            while True:
                _priority, res = await summary_queue.get()
                if res is None:
                    break

                if res.tokens > token_limit and res.tokens < max_tokens:
                    logger.debug(f"Reached {res.url}, summarizing to reduce tokens")
                    content = await self._summarize_result(res, model_id)
                    if content:
                        copy = WebSearchResult.model_validate(res.model_dump())
                        copy.content = content
                        copy.tokens = len(
                            await async_tokenizer(
                                content,
                                tokenizer_fn=self._llm_component.get_tokenizer(
                                    model_id
                                ),
                            )
                        )
                        scraped_results[scraped_results.index(res)] = copy

                    await is_finished_queue.put(asyncio.Event())
                else:
                    logger.debug(f"Skipping summary for {res.url} - within token limit")

        async def check_selection() -> list[WebSearchResult] | None:
            if (
                sum(1 for r in scraped_results if not r.is_in_error and r.is_relevant)
                < self._params.num_references
            ):
                return None

            selected: list[WebSearchResult] = []
            total_tokens = 0

            # Case 1: Prioritize index
            if self._params.index_weight and self._params.index_weight > 0:
                valid_results = [res for res in scraped_results if not res.is_in_error]
                sorted_results = sorted(valid_results, key=lambda x: x.idx or -1)[
                    : self._params.num_references
                ]

            # Case 2: Prioritize token efficiency
            else:
                valid_results = [
                    res
                    for res in scraped_results
                    if not res.is_in_error and res.is_relevant and res.content
                ]
                sorted_results = sorted(valid_results, key=lambda x: x.tokens)

            if len(sorted_results) < self._params.num_references:
                return None  # Not enough valid results yet

            for res in sorted_results:
                if total_tokens + res.tokens > max_tokens:
                    continue
                selected.append(res)
                total_tokens += res.tokens
                if len(selected) >= self._params.num_references:
                    break

            logger.debug(
                f"Current selection: {len(selected)} links, total tokens: {total_tokens}/{max_tokens}"
            )

            if (
                len(selected) >= self._params.num_references
                and total_tokens <= max_tokens
            ):
                logger.debug(
                    f"Find {len(selected)} links with total size {total_tokens}/{max_tokens} "
                )
                return selected
            return None

        scrape_task = [
            asyncio.create_task(scrape_worker())
            for _ in range(self._params.num_concurrent_consumers)
        ]
        summary_tasks = [
            asyncio.create_task(summary_worker())
            for _ in range(
                min(
                    self._params.max_parallel_summary,
                    self._params.num_concurrent_consumers,
                )
            )
        ]

        worker_tasks: list[Task[Any]] = [
            *scrape_task,
            *summary_tasks,
        ]

        async def selection_worker() -> None:
            nonlocal final_selection
            while not final_selection:
                event = await is_finished_queue.get()
                if event is None:
                    break
                result = await check_selection()
                if result:
                    final_selection = result

                    scrape_queue.task_done()
                    summary_queue.task_done()

                    raise CancelledError()

        selections_task = asyncio.create_task(selection_worker())
        all_tasks = [*worker_tasks, selections_task]

        try:
            await asyncio.wait_for(
                selections_task, timeout=self._params.max_timeout_seconds
            )
        except (TimeoutError, CancelledError):
            logger.debug("Completion criteria met or timeout reached")

        for task in all_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*all_tasks, return_exceptions=True)

        # Return results
        total_elapsed = time.perf_counter() - start
        logger.debug(f"⏱️ Total time process_results: {total_elapsed:.3f}s")

        if final_selection:
            logger.debug(f"Returning final selection of {len(final_selection)} links")
            return final_selection
        else:
            logger.debug("No optimal selection found, returning best effort")
            candidates = sorted(
                (r for r in scraped_results if not r.is_in_error and r.is_relevant),
                key=lambda r: r.idx or 0,
            )
            fallback: list[WebSearchResult] = []
            total_tokens = 0
            for r in candidates:
                if total_tokens + r.tokens > max_tokens:
                    continue
                fallback.append(r)
                total_tokens += r.tokens
                if len(fallback) >= self._params.num_references:
                    break
            return fallback

    def _init_params(self) -> None:
        match self._settings.web_search.mode_quality:
            case "accurate":
                self._params = self._settings.web_search.accurate_params
            case "fast":
                self._params = self._settings.web_search.fast_params

        if self._settings.web_search.context_token == 0:
            self._settings.web_search.context_token = None

    def _compute_priority(self, res: WebSearchResult, max_tokens: int) -> float:
        idx = res.idx or 0

        tokens = res.tokens
        normalized_tokens = tokens / max_tokens

        token_exponent_penalty = self._params.token_exponent_penalty or 0.0
        index_weight = self._params.index_weight or 0.0
        token_weight = self._params.token_weight or 0.0

        token_penalty = normalized_tokens**token_exponent_penalty

        priority = float(index_weight * idx + token_weight * token_penalty)
        logger.debug(
            f"Computing priority: index={idx}, tokens={tokens}, max_tokens={max_tokens}, "
            f"normalized_tokens={normalized_tokens:.3f}, penalty={token_penalty:.3f}, priority={priority:.3f}"
        )
        return priority

    async def _scrape_url(self, res: WebSearchResult) -> None:
        start = time.perf_counter()
        try:
            logger.debug(f"Scraping {res.url}")
            response: WebScraperResult = (
                await self._scraper_service.scrape_max_compress(res.url)
            )
            res.content = response.markdown_content
            res.favicon_url = response.favicon_url
            res.content_type = "text/markdown"
            res.is_in_error = False
            logger.debug(f"Scraped {res.url}")
        except asyncio.CancelledError:
            res.is_in_error = True
            raise
        except Exception as e:
            logger.debug(f"Error scraping {res.url}: {e}")
            res.is_in_error = True
        finally:
            elapsed = time.perf_counter() - start
            logger.debug(f"Scraping time {res.url}: {elapsed:.3f}s")

    async def _validate_relevance(
        self, query: str, res: WebSearchResult, model_id: str | None = None
    ) -> bool | None:
        start = time.perf_counter()

        try:
            prompt = await self._build_relevance_prompt(
                query, res.content or "", res.url, model_id
            )
        except Exception as e:
            # Tokenizer or model metadata unavailable; do not send an
            # unmeasured (possibly oversized) request, and do not mark the
            # page itself as failed.
            logger.debug(f"Could not build relevance prompt for {res.url}: {e}")
            return None

        if prompt is None:
            # The mandatory parts (instructions and the user question) alone do
            # not fit the model's input budget. Sending this would only produce a
            # backend error, so skip the request instead.
            logger.debug(
                f"Skipping relevance check for {res.url}: "
                "prompt cannot fit the model context window"
            )
            return None

        try:
            llm = self._llm_component.get_llm(model_id)

            result = await llm.astructured_predict(
                RelevanceOutput,
                prompt,
                # A {"relevant": bool} answer; never "context window - prompt".
                llm_kwargs={"max_tokens": RELEVANCE_MAX_OUTPUT_TOKENS},
            )

            logger.debug(f"LLM response: {result}")
            elapsed = time.perf_counter() - start
            logger.debug(f"Validate time {res.url}: {elapsed:.3f}s")

            return result.relevant if hasattr(result, "relevant") else False

        except Exception as e:
            logger.debug(f"Error during async structured relevance validation: {e}")
            return None

    async def _build_relevance_prompt(
        self,
        query: str,
        content: str,
        url: str,
        model_id: str | None = None,
    ) -> PromptTemplate | None:
        """Build a relevance prompt that fits the target model's token budget.

        The user question and the answer format stay intact; only the page body
        is shortened, at token granularity, so the request the model receives
        always fits ``context_window`` (output budget included).
        """
        tokenizer = self._llm_component.get_tokenizer(model_id)
        if tokenizer is None:
            logger.warning("No tokenizer available; cannot budget relevance prompt")
            return None

        context_window = self._llm_component.metadata(model_id).context_window
        input_budget = (
            int(context_window * MAX_TOKEN_RATIO) - RELEVANCE_MAX_OUTPUT_TOKENS
        )
        if input_budget <= 0:
            logger.warning(
                f"Context window {context_window} leaves no input budget for "
                "relevance checking"
            )
            return None

        instruction = self._render_relevance_prompt(query, "")
        base_tokens = await self._count_tokens(instruction, tokenizer)
        if base_tokens > input_budget:
            logger.debug(
                f"Instructions and question use {base_tokens} tokens, over the "
                f"{input_budget}-token input budget"
            )
            return None

        content_budget = input_budget - base_tokens
        total_tokens = await self._count_tokens(content, tokenizer)

        if total_tokens <= content_budget:
            rendered = self._render_relevance_prompt(query, content)
            if await self._count_tokens(rendered, tokenizer) <= input_budget:
                return PromptTemplate(template=rendered)
            # Tokenizers are not additive across joins; fall through and trim.

        attempt_budget = content_budget
        for _ in range(MAX_SHRINK_ATTEMPTS + 1):
            if attempt_budget <= 0:
                return None

            # Reserve room for the truncation notice, which reports what was cut.
            # If even the notice does not fit, still send the relevant prefix:
            # the question and the answer format matter more than the notice.
            marker = self._truncation_marker(attempt_budget, total_tokens)
            marker_tokens = await self._count_tokens(marker, tokenizer)
            with_marker = marker_tokens < attempt_budget
            body_budget = (
                attempt_budget - marker_tokens if with_marker else attempt_budget
            )

            body = await self._truncate_content(
                content, body_budget, total_tokens, tokenizer
            )
            if body is None:
                return None

            kept_tokens = await self._count_tokens(body, tokenizer)
            fitted_content = body + (
                self._truncation_marker(kept_tokens, total_tokens)
                if with_marker
                else ""
            )
            rendered = self._render_relevance_prompt(query, fitted_content)
            if await self._count_tokens(rendered, tokenizer) <= input_budget:
                logger.debug(
                    f"Relevance prompt for {url}: kept {kept_tokens}/{total_tokens} "
                    f"content tokens within an input budget of {input_budget} "
                    f"(context window {context_window}, "
                    f"{RELEVANCE_MAX_OUTPUT_TOKENS} reserved for output)"
                )
                return PromptTemplate(template=rendered)

            # Re-measured the whole prompt and it is still over budget (token
            # boundary effects at the joins); shrink the content and retry.
            attempt_budget = int(attempt_budget * SHRINK_FACTOR)

        logger.debug(
            f"Could not fit relevance prompt for {url} into {input_budget} tokens"
        )
        return None

    @staticmethod
    def _render_relevance_prompt(query: str, content: str) -> str:
        # TODO: Move to jinja2 templates
        return (
            "You are an assistant that evaluates whether the provided text "
            "contains relevant, factual, and useful information to answer the "
            "question:\n"
            f'"{query}"\n\n'
            "Respond with True or False only.\n\n"
            f"Text to evaluate:\n{content}\n"
        )

    @staticmethod
    def _truncation_marker(kept_tokens: int, total_tokens: int) -> str:
        if kept_tokens >= total_tokens:
            return ""
        return TRUNCATION_MARKER.format(kept=kept_tokens, total=total_tokens)

    async def _truncate_content(
        self,
        content: str,
        token_budget: int,
        total_tokens: int,
        tokenizer: TokenizerBase,
    ) -> str | None:
        """Return the longest token-bounded prefix of ``content``.

        Boundaries are found by measured token counts (not character counts),
        so dense text such as CJK prose or long URLs cannot overflow the
        budget. The cut prefers a line break or whitespace boundary within
        ``BOUNDARY_SNAP_MAX_LOSS`` of the budget so the retained text reads
        naturally.
        """
        if token_budget <= 0 or not content:
            return None

        if total_tokens <= token_budget:
            return content

        # Interpolated search for the largest character prefix within budget.
        # Invariant: content[:low] fits, content[:high] has not been proven to
        # fit. Each probe measures an exact count (no assumed chars-per-token
        # ratio) and scales the remaining budget by the density observed at the
        # current cut, so a handful of probes suffice even for a 1M-char page.
        # This matters when the tokenizer is remote: one HTTP request per probe.
        low, high = 0, len(content)
        tokens_at_low = 0
        best = 0
        for _ in range(MAX_TRUNCATION_PROBES):
            if low >= high:
                break
            remaining_tokens = token_budget - tokens_at_low
            remaining_chars = high - low
            if remaining_tokens <= 0 or remaining_chars <= 0:
                break
            remaining_total = max(total_tokens - tokens_at_low, 1)
            estimate = low + int(remaining_chars * remaining_tokens / remaining_total)
            mid = min(high - 1, max(low + 1, estimate))
            tokens = await self._count_tokens(content[:mid], tokenizer)
            if tokens <= token_budget:
                best = mid
                low = mid
                tokens_at_low = tokens
            else:
                high = mid

        if best <= 0:
            return None

        prefix = content[:best]
        window = int(best * BOUNDARY_SNAP_MAX_LOSS)
        snap_at = max(0, best - window)
        for separator in ("\n", " "):
            index = prefix.rfind(separator, snap_at)
            if index <= 0:
                continue
            snapped = content[: index + 1].rstrip()
            if await self._count_tokens(snapped, tokenizer) <= token_budget:
                return snapped

        return prefix.rstrip()

    async def _count_tokens(self, text: str, tokenizer: TokenizerBase) -> int:
        if isinstance(tokenizer, AsyncTokenizerBase):
            tokenizer_fn = get_async_tokenizer_fn(tokenizer)
        else:
            tokenizer_fn = get_tokenizer_fn(tokenizer)
        return len(await async_tokenizer(text, tokenizer_fn=tokenizer_fn))

    async def _summarize_result(
        self, res: WebSearchResult, model_id: str | None = None
    ) -> str | None:
        """Asynchronously produce a summary and update res.summary."""
        start = time.perf_counter()

        try:
            workflow = await asyncio.to_thread(
                self._summary_builder.build,
                texts=[res.content or ""],
                timeout=self._params.max_summary_timeout_seconds,
            )

            summary_blocks = await workflow.run_summary(
                model_id=model_id,
                prompt=None,
                stream=False,
            )

            summary_content = "\n".join(block.text for block in summary_blocks)
            summary = summary_content.strip() if summary_content else None

            elapsed = time.perf_counter() - start
            logger.debug(f"Summary time {res.url}: {elapsed:.3f}s")

            return summary
        except asyncio.CancelledError:
            logger.debug(f"Summary task for {res.url} was cancelled")
            raise
