from types import SimpleNamespace

from private_gpt.server.models.models_service import ModelsService
from private_gpt.settings.settings import LLMModelConfig, SamplingParams


class _FakeLLMComponent:
    def __init__(
        self, models: dict[str, LLMModelConfig], default_model_id: str
    ) -> None:
        self.llm_models = models
        self.default_model_id = default_model_id

    def get_config(self, model_id: str | None) -> LLMModelConfig:
        if model_id is None or model_id not in self.llm_models:
            raise ValueError(f"Unknown model: {model_id}")
        return self.llm_models[model_id]


def _make_model(
    name: str,
    support_reasoning: bool | None,
    support_image: int | None,
    reasoning_efforts: list[str] | None = None,
) -> LLMModelConfig:
    return LLMModelConfig(
        name=name,
        mode="mock",
        support_reasoning=support_reasoning,
        support_image=support_image,
        reasoning_efforts=reasoning_efforts,
        sampling_params=SamplingParams(max_new_tokens=2048),
    )


def test_capabilities_do_not_fallback_to_default_model_config() -> None:
    default_model = _make_model(
        "default-model", support_reasoning=True, support_image=1
    )
    target_model = _make_model(
        "target-model", support_reasoning=None, support_image=None
    )
    llm_component = _FakeLLMComponent(
        models={
            default_model.name: default_model,
            target_model.name: target_model,
        },
        default_model_id=default_model.name,
    )
    settings = SimpleNamespace(
        chat=SimpleNamespace(allow_reasoning=True, allow_generate_citations=False),
        sandbox=SimpleNamespace(enabled=True),
    )
    service = ModelsService(llm_component=llm_component, settings=settings)

    model_info = service.get_model(target_model.name)

    assert model_info.capabilities is not None
    assert model_info.capabilities.thinking.supported is False
    assert model_info.capabilities.thinking.types.enabled.supported is False
    assert model_info.capabilities.thinking.types.adaptive.supported is False
    assert model_info.capabilities.image_input.supported is False
    assert model_info.capabilities.citations.supported is False
    assert model_info.capabilities.code_execution.supported is False
    assert model_info.capabilities.context_management.supported is False
    assert model_info.capabilities.context_management.clear_thinking_20251015 is None
    assert model_info.capabilities.context_management.clear_tool_uses_20250919 is None
    assert model_info.capabilities.context_management.compact_20260112 is None
    assert model_info.capabilities.effort.supported is False
    assert model_info.capabilities.effort.low.supported is False
    assert model_info.capabilities.effort.medium.supported is False
    assert model_info.capabilities.effort.high.supported is False
    assert model_info.capabilities.effort.max.supported is False


def test_global_reasoning_disable_overrides_model_support() -> None:
    default_model = _make_model(
        "default-model", support_reasoning=True, support_image=None
    )
    llm_component = _FakeLLMComponent(
        models={default_model.name: default_model},
        default_model_id=default_model.name,
    )
    settings = SimpleNamespace(
        chat=SimpleNamespace(allow_reasoning=False, allow_generate_citations=True),
        sandbox=SimpleNamespace(enabled=False),
    )
    service = ModelsService(llm_component=llm_component, settings=settings)

    model_info = service.get_model(default_model.name)

    assert model_info.capabilities is not None
    assert model_info.capabilities.thinking.supported is False
    assert model_info.capabilities.thinking.types.enabled.supported is False
    assert model_info.capabilities.thinking.types.adaptive.supported is False


def _service_with(models: dict[str, LLMModelConfig]) -> ModelsService:
    default_name = next(iter(models))
    settings = SimpleNamespace(
        chat=SimpleNamespace(allow_reasoning=True, allow_generate_citations=False),
        sandbox=SimpleNamespace(enabled=False),
    )
    return ModelsService(
        llm_component=_FakeLLMComponent(models=models, default_model_id=default_name),
        settings=settings,
    )


def test_capability_flags_match_configured_reasoning_efforts() -> None:
    # Two simulated models with different reasoning capabilities.
    limited_model = _make_model(
        "limited-reasoner",
        support_reasoning=True,
        support_image=None,
        reasoning_efforts=["low", "medium"],
    )
    full_model = _make_model(
        "full-reasoner",
        support_reasoning=True,
        support_image=None,
        reasoning_efforts=["low", "medium", "high", "max", "xhigh"],
    )
    service = _service_with(
        {limited_model.name: limited_model, full_model.name: full_model}
    )

    limited_info = service.get_model(limited_model.name)
    assert limited_info.capabilities.effort.supported is True
    assert limited_info.capabilities.effort.low.supported is True
    assert limited_info.capabilities.effort.medium.supported is True
    assert limited_info.capabilities.effort.high.supported is False
    assert limited_info.capabilities.effort.max.supported is False
    assert limited_info.capabilities.effort.xhigh.supported is False

    full_info = service.get_model(full_model.name)
    assert full_info.capabilities.effort.supported is True
    for level in ("low", "medium", "high", "max", "xhigh"):
        assert getattr(full_info.capabilities.effort, level).supported is True


def test_unconfigured_model_advertises_every_level_for_compatibility() -> None:
    legacy_model = _make_model(
        "legacy-reasoner", support_reasoning=True, support_image=None
    )
    service = _service_with({legacy_model.name: legacy_model})

    info = service.get_model(legacy_model.name)
    assert info.capabilities.effort.supported is True
    for level in ("low", "medium", "high", "max", "xhigh"):
        assert getattr(info.capabilities.effort, level).supported is True


def test_model_without_reasoning_advertises_no_effort() -> None:
    plain_model = _make_model(
        "plain-model", support_reasoning=False, support_image=None
    )
    service = _service_with({plain_model.name: plain_model})

    info = service.get_model(plain_model.name)
    assert info.capabilities.thinking.supported is False
    assert info.capabilities.effort.supported is False
    for level in ("low", "medium", "high", "max", "xhigh"):
        assert getattr(info.capabilities.effort, level).supported is False


def test_capability_flags_are_listed_per_model() -> None:
    limited_model = _make_model(
        "limited-reasoner",
        support_reasoning=True,
        support_image=None,
        reasoning_efforts=["low"],
    )
    full_model = _make_model(
        "full-reasoner",
        support_reasoning=True,
        support_image=None,
        reasoning_efforts=["low", "medium", "high", "max", "xhigh"],
    )
    service = _service_with(
        {limited_model.name: limited_model, full_model.name: full_model}
    )

    listing = service.list_models(before_id=None, after_id=None, limit=10)
    flags = {info.id: info.capabilities.effort for info in listing.data}

    assert flags["limited-reasoner"].low.supported is True
    assert flags["limited-reasoner"].high.supported is False
    assert flags["full-reasoner"].xhigh.supported is True
