"""Relevance prompt construction must fit the target model's context window.

The old code built the relevance prompt by interpolating the whole page and
then slicing it at ``context_window * 0.9`` *characters*. Dense text (CJK prose
is more than one token per character) or long URLs blow through that character
cut, and cutting the tail also removed the "Respond with True or False only."
format line and the closing context. These tests pin the request to a fixed
tokenizer and a simulated model that rejects any prompt over its window.
"""

from typing import Any
from unittest.mock import MagicMock

import pytest
from llama_index.core import PromptTemplate
from llama_index.core.base.llms.types import LLMMetadata

from private_gpt.components.llm.tokenizers.tiktoken import TikTokenTokenizer
from private_gpt.components.llm.tokenizers.tokenizer_base import TokenizerBase
from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.processors.select_best_links import (
    MAX_TOKEN_RATIO,
    RELEVANCE_MAX_OUTPUT_TOKENS,
    RelevanceOutput,
    SelectBestLinks,
)

CONTEXT_WINDOW = 1000
INPUT_LIMIT = int(CONTEXT_WINDOW * MAX_TOKEN_RATIO)
INPUT_BUDGET = INPUT_LIMIT - RELEVANCE_MAX_OUTPUT_TOKENS

# Dense CJK prose: tiktoken needs ~1.4 tokens per character here.
CJK_TEXT = "法国的首都是巴黎, 这是一座历史悠久的城市, 拥有许多博物馆和著名建筑. "
CJK_PAGE = CJK_TEXT * 120
URL_PAGE = (
    "https://example.com/search?q=%E4%B8%AD%E6%96%87%E6%90%9C%E7%B4%A2&lang=zh-CN"
    "&page=1&token=abcdef0123456789"
) * 120
SHORT_PAGE = "Kyoto is home to seventeen UNESCO World Heritage sites."

QUERY = "What is the capital of France, and which museums are worth visiting?"


@pytest.fixture(scope="module")
def tokenizer() -> TikTokenTokenizer:
    # A fixed, local tokenizer: no downloads, identical counts on every run.
    return TikTokenTokenizer.from_pretrained(model_id="", encoding_name="cl100k_base")


class WindowEnforcingLLM:
    """Simulated model: rejects prompts that do not fit, answers otherwise.

    The answer is anchored on a keyword unique to the page body so the same
    simulated model can certify that both relevant and irrelevant pages remain
    classifiable after truncation.
    """

    def __init__(self, tokenizer: TokenizerBase, context_window: int) -> None:
        self._tokenizer = tokenizer
        self.metadata = LLMMetadata(context_window=context_window)
        self.calls: list[list[int]] = []

    async def astructured_predict(
        self,
        output_cls: type[RelevanceOutput],
        prompt: PromptTemplate,
        llm_kwargs: dict[str, Any] | None = None,
    ) -> RelevanceOutput:
        del output_cls
        rendered = prompt.format()
        ids = self._tokenizer.encode(rendered)
        self.calls.append(ids)

        max_tokens = (llm_kwargs or {}).get("max_tokens", 0)
        if len(ids) + max_tokens > int(self.metadata.context_window * MAX_TOKEN_RATIO):
            raise ValueError(
                f"prompt of {len(ids)} tokens (+{max_tokens} output) exceeds "
                f"the input limit of {int(self.metadata.context_window * MAX_TOKEN_RATIO)}"
            )

        return RelevanceOutput(relevant="louvre" in rendered.lower())


class FakeLLMComponent:
    def __init__(
        self,
        tokenizer: TokenizerBase | None,
        context_window: int = CONTEXT_WINDOW,
    ) -> None:
        self._tokenizer = tokenizer
        self._llm = WindowEnforcingLLM(tokenizer, context_window)  # type: ignore[arg-type]

    def get_tokenizer(self, model_id: str | None = None) -> TokenizerBase | None:
        return self._tokenizer

    def get_llm(self, model_id: str | None = None) -> WindowEnforcingLLM:
        return self._llm

    def metadata(self, model_id: str | None = None) -> LLMMetadata:
        return self._llm.metadata


def _processor(llm_component: FakeLLMComponent) -> SelectBestLinks:
    settings = MagicMock()
    settings.web_search = MagicMock()
    settings.web_search.mode_quality = "fast"
    settings.web_search.context_token = None
    return SelectBestLinks(
        settings=settings,
        scraper_service=MagicMock(),
        llm_component=llm_component,  # type: ignore[arg-type]
        summary_builder=MagicMock(),
    )


def _result(content: str) -> WebSearchResult:
    return WebSearchResult(
        title="page", url="https://example.com", description="", content=content
    )


async def _build(
    processor: SelectBestLinks, content: str, query: str = QUERY
) -> PromptTemplate | None:
    return await processor._build_relevance_prompt(
        query, content, "https://example.com", None
    )


def _assert_fits(prompt: PromptTemplate, tokenizer: TokenizerBase) -> int:
    ids = tokenizer.encode(prompt.format())
    assert len(ids) <= INPUT_BUDGET, (
        f"prompt uses {len(ids)} input tokens; budget is {INPUT_BUDGET}"
    )
    assert len(ids) + RELEVANCE_MAX_OUTPUT_TOKENS <= INPUT_LIMIT
    return len(ids)


async def test_cjk_page_is_cut_by_tokens_not_characters(tokenizer):
    """A character cut would keep ~1000 chars = ~1300 tokens and overflow."""
    processor = _processor(FakeLLMComponent(tokenizer))

    prompt = await _build(processor, CJK_PAGE)
    assert prompt is not None
    _assert_fits(prompt, tokenizer)

    rendered = prompt.format()
    # The tail remains: question and judgement format are not sliced off.
    assert QUERY in rendered
    assert "Respond with True or False only." in rendered
    assert rendered.rstrip().endswith("...]")


async def test_long_url_page_is_cut_by_tokens(tokenizer):
    processor = _processor(FakeLLMComponent(tokenizer))

    prompt = await _build(processor, URL_PAGE)
    assert prompt is not None
    _assert_fits(prompt, tokenizer)
    assert QUERY in prompt.format()


async def test_short_page_is_kept_whole(tokenizer):
    processor = _processor(FakeLLMComponent(tokenizer))

    prompt = await _build(processor, SHORT_PAGE)
    assert prompt is not None
    rendered = prompt.format()
    assert SHORT_PAGE in rendered
    assert "content truncated" not in rendered
    _assert_fits(prompt, tokenizer)


async def test_truncation_is_explainable(tokenizer):
    processor = _processor(FakeLLMComponent(tokenizer))

    prompt = await _build(processor, CJK_PAGE)
    assert prompt is not None
    rendered = prompt.format()

    assert "content truncated to fit the model context window" in rendered
    # Reports what was kept and what the page really contained.
    details = rendered.split("(kept ", 1)[1].split(")", 1)[0]
    kept, total = (int(part) for part in details.removesuffix(" tokens").split(" of "))
    assert total == len(tokenizer.encode(CJK_PAGE))
    assert 0 < kept < total


async def test_relevant_and_irrelevant_pages_are_classifiable(tokenizer):
    """Cutting must not make the classifier unable to tell the two apart."""
    processor = _processor(FakeLLMComponent(tokenizer))

    # The signal sits at the start so it survives a prefix truncation.
    relevant_page = "The Louvre museum in Paris is worth visiting. " + CJK_TEXT * 30
    irrelevant_page = "A page about banana farming. " + CJK_TEXT * 30
    for page in (relevant_page, irrelevant_page):
        assert len(tokenizer.encode(page)) > INPUT_BUDGET  # truncated, not sent whole

    relevant = await processor._validate_relevance(QUERY, _result(relevant_page), None)
    irrelevant = await processor._validate_relevance(
        QUERY, _result(irrelevant_page), None
    )
    assert relevant is True
    assert irrelevant is False
    # The simulated model never rejected a request.
    assert len(processor._llm_component._llm.calls) == 2


async def test_no_request_when_even_question_cannot_fit(tokenizer):
    """An impossible window yields no request at all, not an invalid one."""
    processor = _processor(FakeLLMComponent(tokenizer, context_window=128))

    long_query = " ".join(["explain"] * 400)
    outcome = await processor._validate_relevance(long_query, _result(SHORT_PAGE), None)
    assert outcome is None
    assert processor._llm_component._llm.calls == []


async def test_output_budget_is_reserved(tokenizer):
    processor = _processor(FakeLLMComponent(tokenizer))

    prompt = await _build(processor, CJK_PAGE)
    assert prompt is not None
    ids = _assert_fits(prompt, tokenizer)
    assert ids + RELEVANCE_MAX_OUTPUT_TOKENS <= INPUT_LIMIT


async def test_truncated_page_prefers_natural_boundary(tokenizer):
    processor = _processor(FakeLLMComponent(tokenizer))

    lines = "\n".join(f"Line {i}: the capital of France is Paris." for i in range(200))
    prompt = await _build(processor, lines)
    assert prompt is not None
    _assert_fits(prompt, tokenizer)
    body = prompt.format().split("Text to evaluate:\n", 1)[1]
    body = body.split("\n\n[...", 1)[0]
    assert body.rstrip().endswith("Paris.")


async def test_no_tokenizer_skips_request():
    """Without a tokenizer the budget cannot be proven, so nothing is sent."""
    processor = _processor(FakeLLMComponent(None))

    outcome = await processor._validate_relevance(QUERY, _result(SHORT_PAGE), None)
    assert outcome is None
    assert processor._llm_component._llm.calls == []
