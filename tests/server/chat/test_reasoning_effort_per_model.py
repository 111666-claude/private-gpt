"""End-to-end checks for per-model reasoning effort configuration.

Two simulated models with different reasoning capabilities are bound into the
real application injector:

* ``limited-reasoner`` only supports ``low`` and ``medium``;
* ``full-reasoner`` supports every effort level.

The tests cover the three surfaces that must follow the same configuration:
the model list capability flags, forwarding of legal requests, and rejection
of illegal requests without ever calling the model.
"""

from unittest.mock import AsyncMock, Mock

import pytest
from httpx import AsyncClient

from private_gpt.chat.input_models import (
    MessageInput,
    OutputConfigInput,
    Thinking,
)
from private_gpt.components.llm.llm_component import LLMComponent
from private_gpt.server.chat.chat_router import ChatBody
from private_gpt.settings.settings import LLMModelConfig
from tests.fixtures.mock_function_llm import get_mock_function_calling_llm
from tests.fixtures.mock_injector import MockInjector

LIMITED_MODEL = "limited-reasoner"
FULL_MODEL = "full-reasoner"


def _model_configs() -> dict[str, LLMModelConfig]:
    return {
        LIMITED_MODEL: LLMModelConfig(
            name=LIMITED_MODEL,
            mode="mock",
            support_reasoning=True,
            reasoning_efforts=["low", "medium"],
        ),
        FULL_MODEL: LLMModelConfig(
            name=FULL_MODEL,
            mode="mock",
            support_reasoning=True,
            reasoning_efforts=["low", "medium", "high", "max", "xhigh"],
        ),
    }


def _bind_two_mock_models(injector: MockInjector) -> dict[str, Mock]:
    """Bind two simulated models, each with its own call-counting mock LLM."""
    llm_component = injector.get(LLMComponent)

    mocks: dict[str, Mock] = {}
    for model_id, config in _model_configs().items():
        mock_llm = get_mock_function_calling_llm(["ok"])
        # The fixture replaces astream_chat_with_tools with a plain coroutine
        # function; wrap it in an AsyncMock so calls (and kwargs) are recorded.
        original = mock_llm.astream_chat_with_tools
        mock_llm.astream_chat_with_tools = AsyncMock(wraps=original)
        mocks[model_id] = mock_llm
        llm_component.llm_models[model_id] = config

    def get_llm(model_id: str | None = None) -> Mock:
        return mocks[model_id or LIMITED_MODEL]

    llm_component.get_llm = Mock(side_effect=get_llm)
    llm_component.get_config = Mock(
        side_effect=lambda model_id=None: _model_configs()[model_id or LIMITED_MODEL]
    )
    injector.bind_mock(LLMComponent, llm_component)
    return mocks


def _chat_body(model: str, effort: str | None) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[MessageInput(content="Think about this", role="user")],
        stream=False,
        thinking=Thinking(enabled=True),
        output_config=OutputConfigInput(effort=effort),
    )


@pytest.mark.anyio
async def test_model_list_advertises_configured_effort_flags(
    async_test_client: AsyncClient, injector: MockInjector
) -> None:
    _bind_two_mock_models(injector)

    response = await async_test_client.get("/v1/models")
    assert response.status_code == 200

    capabilities = {
        item["id"]: item["capabilities"]["effort"] for item in response.json()["data"]
    }

    limited = capabilities[LIMITED_MODEL]
    assert limited["supported"] is True
    assert limited["low"]["supported"] is True
    assert limited["medium"]["supported"] is True
    for level in ("high", "max", "xhigh"):
        assert limited[level]["supported"] is False

    full = capabilities[FULL_MODEL]
    for level in ("low", "medium", "high", "max", "xhigh"):
        assert full[level]["supported"] is True


@pytest.mark.anyio
async def test_supported_effort_is_forwarded_to_the_model(
    async_test_client: AsyncClient, injector: MockInjector
) -> None:
    mocks = _bind_two_mock_models(injector)

    response = await async_test_client.post(
        "/v1/messages",
        json=_chat_body(LIMITED_MODEL, "medium").model_dump(),
    )

    assert response.status_code == 200
    # The legal request reached the simulated model exactly once.
    assert mocks[LIMITED_MODEL].astream_chat_with_tools.call_count == 1
    _, kwargs = mocks[LIMITED_MODEL].astream_chat_with_tools.call_args
    assert kwargs["reasoning_effort"] == "medium"
    # The other model was never touched.
    assert mocks[FULL_MODEL].astream_chat_with_tools.call_count == 0


@pytest.mark.anyio
async def test_full_reasoner_accepts_its_highest_configured_effort(
    async_test_client: AsyncClient, injector: MockInjector
) -> None:
    mocks = _bind_two_mock_models(injector)

    response = await async_test_client.post(
        "/v1/messages",
        json=_chat_body(FULL_MODEL, "xhigh").model_dump(),
    )

    assert response.status_code == 200
    assert mocks[FULL_MODEL].astream_chat_with_tools.call_count == 1
    _, kwargs = mocks[FULL_MODEL].astream_chat_with_tools.call_args
    assert kwargs["reasoning_effort"] == "xhigh"


@pytest.mark.anyio
@pytest.mark.parametrize("unsupported_effort", ["high", "max", "xhigh"])
async def test_unsupported_effort_is_rejected_with_zero_model_calls(
    async_test_client: AsyncClient,
    injector: MockInjector,
    unsupported_effort: str,
) -> None:
    mocks = _bind_two_mock_models(injector)

    response = await async_test_client.post(
        "/v1/messages",
        json=_chat_body(LIMITED_MODEL, unsupported_effort).model_dump(),
    )

    assert response.status_code == 400
    payload = response.json()
    # The explanation survives the stream event round-trip; the structured
    # error code is asserted in the interceptor unit tests instead.
    explanation = payload["error"]["detail"]["explanation"]
    assert unsupported_effort in explanation
    assert LIMITED_MODEL in explanation

    # The rejection happens before any model invocation: zero calls on every
    # simulated model.
    for mock_llm in mocks.values():
        assert mock_llm.astream_chat_with_tools.call_count == 0
        mock_llm.achat.assert_not_called()
        mock_llm.chat.assert_not_called()
