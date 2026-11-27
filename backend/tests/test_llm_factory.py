import pytest
from pydantic import SecretStr

from app.config import Settings
from app.llm import create_provider
from app.llm.gemini import GeminiProvider
from app.llm.ollama import OllamaProvider


def _settings(**overrides: object) -> Settings:
    # Validate from a plain dict so the developer's real .env and environment are ignored.
    return Settings.model_validate(overrides)


async def test_selects_gemini() -> None:
    provider = create_provider(
        _settings(llm_provider="gemini", gemini_api_key=SecretStr("k"), gemini_model="g-model")
    )

    assert isinstance(provider, GeminiProvider)
    assert provider.model == "g-model"
    await provider.aclose()


async def test_selects_ollama() -> None:
    provider = create_provider(_settings(llm_provider="ollama", ollama_model="o-model"))

    assert isinstance(provider, OllamaProvider)
    assert provider.model == "o-model"
    await provider.aclose()


@pytest.mark.parametrize("api_key", [None, SecretStr("")])
def test_gemini_requires_an_api_key(api_key: SecretStr | None) -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_provider(_settings(llm_provider="gemini", gemini_api_key=api_key))
